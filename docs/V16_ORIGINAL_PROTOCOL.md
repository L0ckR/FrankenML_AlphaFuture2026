# v16: протокол проверки исходных задач

Этот протокол сравнивает целого агента на двух **ранее раскрытых development-разбиениях исходного хакатона**. Это диагностическое воспроизведение, а не новый независимый test. Метрики не являются баллами Boosters и не подтверждают цель 30+. Ответы настоящего test организаторов не использовались.

Основной машиночитаемый источник — [замороженный протокол](../experiments/v16_original/agents/protocol.json), созданный 2026-10-21 в 17:22:42 UTC. **Фактический статус — INCOMPLETE:** завершены четыре offline-запуска, два `adaptive` не начаты из-за лимита провайдера; один завершённый offline-запуск не прошёл проверку полного refit. Поэтому `experiments/v16_original/agents/comparison.json` отсутствует и outer-оценка этой серии не проводилась. Сам факт завершения процесса и наличия predictions не означает успешного полного обучения или улучшения качества.

## Кейсы и прежнее раскрытие

| Case | Задача и метрика | Train / diagnostic holdout | Признаки | Происхождение разбиения |
| --- | --- | ---: | ---: | --- |
| `original_regression` | `site_eui`, RMSE ↓ | 35 000 / 18 308 | 62 | Зафиксированные периоды 1–4 → 5 из `local_v10/benchmarks/v10_full72` |
| `original_classification_shift` | `attack_cat`, Macro-F1 ↑ | 74 509 / 13 161 | 42 | Зафиксированный domain-shift split из `local_v10/diagnostic_shift_benchmarks/v10_frozen_shift_1200` |

Классификация использует все десять строковых классов: Analysis, Backdoor, DoS, Exploits, Fuzzers, Generic, Normal, Reconnaissance, Shellcode, Worms. Macro-F1 вычисляется по этому полному списку с `zero_division=0`. Идентификатор строк в обоих кейсах — исходный `id`; порядок проверяется перед оценкой.

Оба исходных split существовали до этой подготовки и ранее использовались при разработке. Classification shift был построен с использованием feature-only различий train/test и групп одинаковых признаков; его последующее раскрытие всё равно делает текущую проверку development. Новый split или seed по текущим результатам не выбирался. В каждом кейсе пересечение точных групп признаков между train и holdout равно нулю.

[Подготовка](../scripts/prepare_v16_original.py) сохраняет исходные значения, названия столбцов, идентификаторы и словари. В `task.md` изменены пути и размеры и добавлено предупреждение о диагностическом статусе. Target отсутствует в агентском `data/test.csv`; `sample_submission.csv` содержит константу из train, а не ответы holdout. Evaluator-файлы лежат отдельно в `.local_setup/v16_original/evaluator/` и не копируются в рабочую папку агента. Подготовка не обучает модели и не считает качество.

Поля metadata отражают историю явно: `audit_labels_previously_revealed=true`, `fresh_holdout=false`, `independent_holdout=false`, `frozen_before_any_model_run=false`, `frozen_before_current_v16_comparison=true`. Отсутствие evaluator-меток у текущего процесса агента не отменяет их прежнее использование разработчиками.

## Сравниваемые режимы

| Режим | Архив | LLM | Что позволяет сравнить |
| --- | --- | --- | --- |
| `previous_offline` | v15 | Отключена | Предыдущий агент при том же бюджете |
| `offline` | Финальный v16 | Отключена | Изменения реализации относительно v15 |
| `adaptive` | Тот же финальный v16 | Живая GLM-5.3 | Дополнительное поведение агента с LLM |

Для каждого case/mode зафиксированы **900 секунд, максимум 24 trial, 4 CPU, 8192 MiB и seed 20261025**. Политика поиска — `portfolio`. Процесс закрепляется за четырьмя CPU через `taskset`; число потоков OpenMP/BLAS также равно четырём. Номера CPU сохраняются в `launch.json`. Параллельные процессы используют отдельные группы CPU, однако общая машина и планировщик остаются источниками вариации времени.

Для LLM: `llm_loop=adaptive`, feature coder включён, максимум 8 вызовов, наблюдаемый лимит 32 000 output tokens, контекст 18 000 символов. Лимит токенов блокирует следующие вызовы; он не обрывает уже начатый ответ и не учитывает неизвестное потребление при timeout. Время API, повторов и обучения входит в общий бюджет. Внешний watchdog допускает ещё 45 секунд для завершения процесса; это не дополнительный запланированный бюджет поиска.

Провайдер — **OpenCode Go, модель `glm-5.3`, Chat Completions API**, с предусмотренными заголовками `opencode_go`. Это пользовательский API, а не LLM-инфраструктура организаторов хакатона. Поведение, доступность и стоимость не переносимы на их среду автоматически. Идентичность endpoint проверяется SHA-256; ключ передаётся через `OPENAI_API_KEY` в окружении, не сохраняется в протоколе. Режимы offline запускаются без `OPENAI_*`. Параметры провайдера должны совпасть с freeze; даже при фиксированном seed ответ API может быть недетерминированным.

## Фактически завершённые запуски 900/24

| Case / режим | Inner selection score | Успешных trial | Refits со статусом `ok` | Wall time | До outer |
| --- | ---: | ---: | ---: | ---: | --- |
| Regression / `previous_offline` | RMSE 29.940632 | 24 | 3/3 | 138.8 s | PASS |
| Regression / `offline` | RMSE 29.940632 | 24 | 3/3 | 160.1 s | PASS |
| Classification shift / `previous_offline` | Macro-F1 0.618516 | 15 | 3/3 | 735.8 s | PASS |
| Classification shift / `offline` | Macro-F1 0.621932 | 13 | 2/3 | 862.6 s | **FAIL: полный refit не завершён** |

Эти числа — только внутренний выбор моделей, не outer-метрики. У regression v15/v16 также совпадает SHA итогового CSV. В [classification v16](../experiments/v16_original/agents/runs/offline/original_classification_shift/result.json) CatBoost досрочно остановлен по deadline на 201 из 372 запрошенных итераций, ExtraTrees получил timeout, HistGradientBoosting завершил 384 итерации. Таким образом, даже два refit со статусом `ok` не означают два полностью выполненных задания: CatBoost усечён. `full_refit_complete=false` и `passed_pre_outer=false` сохраняются, несмотря на общий runtime-статус `completed` и наличие CSV.

Оба `adaptive` отмечены [not_started_due_to_provider_quota](../experiments/v16_original/agents/pending_llm.json). Это запись о незапущенной работе, а не completion receipt. Исторический протокол остаётся GLM-5.3; последующая проверка v17 с другим LLM должна иметь отдельный протокол и не завершает задним числом эти шесть v16-запусков.

## Фиксация и порядок оценки

[Runner](../scripts/run_v16_transfer.py) фиксирует архивы, входные файлы, manifest, evaluator-файлы, зависимые benchmark-скрипты, оригинальный `requirements.txt`, Python binary и версии библиотек. `freeze` и `validate` проверяют байты evaluator-файлов по хешу, но не загружают массивы ответов. `run` не открывает evaluator-массивы.

Каждый запуск сначала сохраняет `result.json` и completion receipt с хешем итогового `submission.csv`. Только когда все три режима на обоих кейсах завершены, evaluator проверяет receipts, архивы, split/input hashes и неизменность predictions, затем один раз открывает evaluator-массивы. Неуспешные запуски учитываются как ошибки; неудобные результаты не исключаются. Повторная оценка существующего `comparison.json` запрещена; начало оценки также сохраняется отдельным файлом до чтения меток.

В сравнении нужно показывать все режимы, outer-метрики, ошибки/timeout, wall time, одинаковость внутренних split, реальную активность LLM и результаты аудита её действий. Проверка scalar-ссылок сопоставляет наблюдения с сохранёнными trial/research records; она не доказывает корректность всего свободного текста рассуждений. Вес LLM-кандидата в ансамбле сам по себе не доказывает его причинный вклад.

Замороженный архив v16 и условия этих измерений не менялись. Последующая разработка v17 хранится отдельно от этого исторического сравнения; его ошибки и незавершённые режимы не заменяются новой версией. Единственный split на кейс и недетерминированный API не позволяют приписывать разницу отдельной функции или утверждать статистическую значимость.

## Контрольные суммы

Полные хеши CSV, словарей, task descriptions и evaluator-файлов находятся в [manifest](../experiments/v16_original/data_manifest.json) и protocol. Ключевые SHA-256:

| Артефакт | SHA-256 |
| --- | --- |
| Финальный `submissions/frankenml_solution_v16_flat.zip` | `1e7305309554b93391167b1d949c2ef34730b8bce9ec88254b3c29cc446ba032` |
| `submissions/frankenml_solution_v15_flat.zip` | `39b2ffd1a711968a5c07838dbb872991c94933055ee11e3b09c337e46851f700` |
| `experiments/v16_original/agents/protocol.json` | `59a54cf702802481e5257f4d3fde7a8df2964d53b88992e54100099abbc93e47` |
| `experiments/v16_original/data_manifest.json` | `85e02ac3cb326c377fe96f858b55a68f07d7040b69ad8137806aa61046b9b7b2` |
| Regression `outer_split.npz` | `c9b3104aadd90c88778b63aa6b23dab4173cb000aca28a0feac80bfe03658c08` |
| Classification shift `outer_split.npz` | `d256882f93d16c92324c629095bb6b4cc318228c60b86282f401fe44259f510f` |
| Оригинальный `official/requirements.txt` | `9173b0388532fbd2a709e4f4b3029e3b9ccab685fce43a85261ffa1ba95efbe6` |
| Endpoint провайдера без ключа | `1d0c8dae4013f0dd0883ac7692d61535aa7cdbad5eab0302c57fa1d0f07fe77a` |

Среда freeze: `/usr/bin/python3.12`; numpy 1.26.4, pandas 2.2.3, scipy 1.12.0, scikit-learn 1.5.2, CatBoost 1.2.8, LightGBM 4.6.0, XGBoost 2.1.4, openai 1.68.2. Новые библиотеки в контракт задания не добавлены.

## Воспроизведение

Из корня репозитория существующий протокол можно проверить без обучения и оценки:

```bash
/usr/bin/python3.12 scripts/run_v16_transfer.py validate \
  --protocol experiments/v16_original/agents/protocol.json
```

Для отдельного повторения нужны существующие локальные исходные материалы и предварительно настроенные `OPENAI_BASE_URL`, `OPENAI_MODEL=glm-5.3`, `OPENAI_API_KEY`. Точное содержимое текущего freeze не перезаписывается. Создать новый каталог, например `experiments/v16_original/replay_01`, и новый freeze:

```bash
/usr/bin/python3.12 scripts/run_v16_transfer.py freeze \
  --manifest experiments/v16_original/data_manifest.json \
  --archive submissions/frankenml_solution_v16_flat.zip \
  --previous-archive submissions/frankenml_solution_v15_flat.zip \
  --output-root experiments/v16_original/replay_01 \
  --seconds 900 --trials 24 --threads 4 --memory-mb 8192 \
  --seed 20261025 --llm-max-calls 8 --llm-max-tokens 32000 \
  --llm-context-chars 18000

for case_name in original_regression original_classification_shift; do
  for mode_name in previous_offline offline adaptive; do
    /usr/bin/python3.12 scripts/run_v16_transfer.py run \
      --protocol experiments/v16_original/replay_01/protocol.json \
      --case "$case_name" --mode "$mode_name" --cpus 0-3
  done
done

/usr/bin/python3.12 scripts/run_v16_transfer.py evaluate \
  --protocol experiments/v16_original/replay_01/protocol.json
```

Номера CPU должны существовать на машине. Freeze хранит абсолютные пути и хеш Python binary; перенос на другую машину требует собственного нового протокола с документированными отличиями. Нельзя выдавать такой повтор за байтовое воспроизведение исходного окружения или выбирать лучший из повторов без раскрытия всей серии.

## Отдельные regression diagnostics: 1800 секунд / 72 trial

Завершены три offline-запуска на том же раскрытом period-5 regression split. Они **не являются результатами протокола 900/24**: отличаются лимиты; промежуточный и финальный v16 также имеют разные архивы.

| Архив и запуск | Diagnostic RMSE ↓ | Inner ensemble RMSE ↓ | Успешных trial | Wall time |
| --- | ---: | ---: | ---: | ---: |
| v15, `baselines/v15_1800/regression` | 41.085404 | 29.743704 | 52 | 261.8 s |
| Промежуточный v16, `baselines/v16_development_1800/regression` | 41.914677 | 29.842570 | 45 | 214.6 s |
| Финальный v16, `baselines/v16_final_1800/regression` | **41.085404** | 29.743704 | 52 | 288.3 s |

Все получили лимит 1800 секунд, до 72 trial и 4 CPU и успешно переобучили три финальные модели. Поиск завершился по `search_exhausted`, не по исчерпанию времени. Промежуточный архив имеет SHA-256 `a92ae1d0e0cce0b725a5c3aa81f3fa39513e1f0ac88c2fbc2bed196caffb7c63` и отличается от финального v16.

[Результат финального v16](../experiments/v16_original/baselines/v16_final_1800/regression/result.json): RMSE **41.085404409935165**, inner ensemble RMSE 29.743703627580544. Финальная версия в точности восстановила метрику v15 и SHA его итогового CSV `c572de0a5c3dd046b6dbae15c946190beb6f13a3df8f98705245e7093b90a758`. Это восстановление прежнего качества после снятия неудачного изменения, а не улучшение относительно v15.

Ухудшение составило 0.829273 RMSE. Ни одна из трёх новых автоматических history-конфигураций не попала в ансамбль. У всех 32 общих конфигураций inner score и iteration count совпали. Добавленные стартовые рецепты изменили поиск по top-five parents и последующим мутациям; сильнейшая посещённая v15 конфигурация не была посещена промежуточным v16. Это согласуется с чувствительностью траектории поиска, а не с ухудшением predictions выбранной новой history-модели.

По этому и ручным ablation-результатам новые history-возможности оставлены явно доступными LLM, а три автоматических стартовых рецепта исключены из финального архива до его freeze. Подробнее: [разбор траектории](../experiments/v16_original/regression/whole_agent_path_audit.json) и [исследовательский отчёт](../experiments/v16_original/regression/REPORT.md). Старый отрицательный результат сохранён отдельной строкой; финальный повтор его не заменяет.

## Сильные ручные решения и внешние источники

В рамках текущих шести запусков отдельный независимый strong reference не обучается. Контроли — v15 offline и v16 offline. Ручные исследования помогают понять доступные инструменты, но имеют другую процедуру выбора, бюджеты и/или split.

- **Регрессия:** в ручном fixed-refit ablation CatBoost history baseline получил 41.750572 RMSE на period 5; добавление elapsed time и строго прошлых target trends — 39.137146. Параметры и число итераций выбирались на period 4, но period 5 уже был раскрыт до этого исследования. Это перспективный ручной кандидат, не качество целого агента и не независимая победа LLM. Совмещение lag и trend в Fair LightGBM ухудшило period 5 с 43.411621 до 45.566594 несмотря на улучшение предыдущих окон. Исследовательские 38.121 RMSE с early stopping на самом period 5 не используются как headline.
- **Классификация:** ручной baseline имел development Macro-F1 0.640019; добавка 25% semantic ExtraTrees — 0.645759, gate 0.624421 → 0.631162. Разбиение здесь — `local_v9/classification_shift/split.npz`, поэтому это не контроль текущего `original_classification_shift`. Gate использовался в нескольких development-проверках; описательный 95% group-bootstrap интервал прироста [−0.001797; 0.015651] включает ноль. См. [полный отчёт и matched-seed ablation](../experiments/v16_original/classification/README.md). Эти признаки предложены исследователем; сам факт их выразимости через coder не доказывает, что живая LLM самостоятельно изобретёт полезную формулу.

Происхождение регрессионных данных как преобразованного WiDS Datathon 2022 выведено из схемы и размеров, без скачивания исходных ответов. [Официальный список победителей WiDS](https://www.widsworldwide.org/get-inspired/blog/wids-datathon-impact-2022/) подтверждает команды первых трёх мест; воспроизводимый код этих победителей в проверенных доступных источниках не найден. [Imputers](https://github.com/nd265/wids-2022-datathon) сообщают 16-е место и Kaggle RMSE 19.425, но это другой test. В проверенном [авторском notebook](https://github.com/nd265/wids-2022-datathon/blob/main/src/wids-2022-datathon-imputers.ipynb) target encoding вычисляется до CV split, поэтому его CV содержит утечку; GPU-ансамбль и исключения конкретных регионов также не являются готовой общей процедурой. Переносимая идея из него и [другого авторского writeup](https://www.kaggle.com/competitions/widsdatathon2022/writeups/leonie-solution-writeup) — корректно представлять повторяющиеся сущности и оценивать историю внутри временной границы.

Источник классификации явно указан в задании и подтверждён [авторами UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset). [Kaggle LightGBM notebook](https://www.kaggle.com/khairulislam/unsw-nb15-lightgbm), проверенный по [авторской копии](https://github.com/khairulislam/Anomaly-Detection-on-UNSW-NB15/blob/master/Code/unsw-nb15-lightgbm.ipynb), решает бинарный `label`; отдельные опыты используют test для early stopping или обучения. Его высокие F1 несопоставимы с десятиклассовым Macro-F1 на нашем split. [Авторская работа с Macro-F1 0.5916](https://iieta.org/journals/ijsse/paper/10.18280/ijsse.160714) использует объединённый random split и тоже не даёт сопоставимый benchmark. Проверяемого SOTA для ровно нашего разбиения и метрики не установлено.

Внешние notebook изучались как источники гипотез; дополнительные обучающие строки и исходные test labels не загружались в эти эксперименты или submission. Близость к лучшему Kaggle-решению и уровень Grandmaster данным протоколом не установлены.

## Отдельная проверка переноса

[Transfer protocol](../experiments/v16_transfer/agents/protocol.json), SHA-256 `eb4b0a9356497174514d8fd23bd900658c06b0650d8f42e6f88db049279c7f76`, использует те же архивы, режимы и бюджеты на заранее подготовленных `synthetic_panel` и UCI `steel_faults`. Это отдельная серия с собственным manifest и результатами. Синтетическая задача проверяет заданный механизм repeated-entity history и cold entities; она не представляет реальное SOTA. Два transfer-кейса не превращают ранее раскрытые исходные разбиения в независимую оценку и не доказывают общую способность агента решать соревнования на уровне Grandmaster.

В отличие от исходного протокола, transfer-серия завершена и оценена: [supplemental comparison](../experiments/v16_transfer/references/comparison.json). Synthetic outer RMSE: обе offline-версии 15.257227, живая GLM adaptive 14.017927, независимый практический reference 24.368243. Steel Plates Macro-F1: обе offline-версии 0.824468, reference 0.835354; adaptive также 0.824468, но это builtin fallback после четырёх API 429 и неуспех проверки живой LLM. Общий статус transfer-серии — FAIL из-за отсутствующего LLM evidence на Steel Plates. Reference-протокол был добавлен после начала agent fits, до открытия новых outer labels; это объявленное дополнение, не первоначальная preregistration и не проверенный SOTA.

[Аудит рассуждений](../experiments/v16_transfer/llm_reasoning_review.md) зафиксировал реальные feature-гипотезы и отрицательную обратную связь, а также ошибки свободной аргументации. В v16 `builtin_only` мог включать потомков LLM, а вложенный `candidate.effective_config` — устаревшие поля; authoritative actual config находится в верхнем `trial.effective_config`. **Замороженный ZIP v16 не менялся.** Последующие исходники v17 исправляют ancestry и stale nested effective metadata; их результаты и изменения должны оцениваться отдельно и не исправляют исторические evidence задним числом.
