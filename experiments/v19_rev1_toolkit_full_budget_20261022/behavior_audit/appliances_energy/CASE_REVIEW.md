# Appliances Energy: завершённый аудит поведения V19 rev1

Обе попытки завершились с harness PASS. Проверены **17/17 hashes доставленных payload и 154/154 worker toolkit flags**: 79 off и 75 on. Первые девять рецептов, внутренних оценок и split hashes совпадают. Читались только сохранённые JSON/JSONL; внешние labels, CSV/NPZ, predictions и модели не открывались. Этот отчёт описывает исполнение и внутреннее evidence, а не внешнее качество или SOTA.

## Идентичность и расход

- Source archive SHA256: `6cd14f55c8beaaadb21b7d63b8657c09152f953aa6e9c2d8e4fb03cee45385a4`.
- Frozen plan SHA256: `8a25aab3be8b3f2c9e61ae6170d60dbd46e4ba0b0e09bbb20027c844fd0ffd45`.
- Schema3 auditor SHA256: `7a60c0876b23d68d58a21b9d47aa7ea1189d4005b4476965009578601fd04e43`.
- [Machine-readable summary](case_summary.json) SHA256: `dba3ce8df0e52dbdd4126b55eaa67fcb944cc6d537effd7795284d63b9e76530` содержит hashes использованных JSON, каждого worker result, контекстов и detailed trace. [Неизменённый вывод auditor](toolkit_behavior.json) отделяет physical fits, cached references и citations.

| Фактический расход | Toolkit off | Toolkit on |
|---|---:|---:|
| Harness wall | 1007.621 s | 932.738 s |
| Primary: попытки / успешные | 72 / 72 | 72 / 72 |
| Новые secondary fits / cache reuse | 4 / 0 | 0 / 0 |
| Полные refits | 3 / 3 успешны | 3 / 3 успешны |
| API: успешные / попытки | 7 / 8 | 9 / 9 |
| API wall | 793.788 s | 650.504 s |
| Observed completion / prompt tokens | 54302 / 65156 | 47986 / 94443 |
| Output budget charged | 57502 | 47986 |

Один off planner-call 6 завершился `TimeoutError` через 180.103 s; к бюджету добавлен conservative unknown-usage charge 3200. Локальных `llm_degraded`/TypeError нет. Оба поиска достигли 72 primary records, затем выполнили review и refit значительно раньше лимита 10620 s; API ceiling 12 не достигнут. Перед review `can_start_research=false` при сохранённом резерве: для off остаток output 19004/reserve 15193, для on 24350/reserve 14494. Это фактический короткий поиск до лимита trials, а не трёхчасовое использование всего wall. Search expansion выбирал родителей за пределами лидера: 26 off / 37 on scans, пять семейств в истории.

## Контракт, единицы и время

Первые два запроса каждой ветви получили **все 28 predictor units**: date/UTC-parsed timestamp, lights/Wh, температуры/C, влажность/%, давление/mm Hg, ветер/m/s, видимость/km, rv1/rv2/dimensionless. Они также получили задачу с original Appliances/Wh и просьбой о суточном зазоре. Generated code в обеих ветвях использует `pd.to_datetime(..., utc=True)`, сохраняет исходные столбцы и добавляет только время суток: off один hour+minute/60, on sin/cos. Ошибки перевода единиц не обнаружены. Строки UTC — договор парсинга исходных timestamp, а не доказательство часового пояса физического дома.

При упаковке последующих запросов полное task prose исчезло: текст Wh/24h присутствует только в calls 1–2. Schema сократилась с 28 до 20, затем 5; original units у оставшихся колонок сохранены. Наличие словаря на диске не означает доставку всего словаря позднему planner/review.

Обе ветви реально выбрали `temporal_holdout`: 12515 train / 3129 validation, duplicate overlap 0, excluded rows 0, split hash `f9538fc56e578ee49947bf0f`. По сохранённым границам между train maximum и validation minimum **600 секунд**, без duration embargo. Внешний sealed contract отдельно предусматривает последние 20% timestamps и 24h embargo,144 исключённые строки. Его metadata прочитана; arrays не перепроверялись. Точная формулировка в calls 1–2: “use later training periods for validation with a 24-hour gap where possible.” Это методологическая рекомендация с оговоркой, а не безусловный обязательный машинный контракт. В frozen parser/config/split API нет параметра validation gap: `Engine.__init__` (`src/frankenml_engine.py:52`) вызывает `make_split(task, seed)` ещё до LLM; `src/frankenml_data.py:768–769` разделяет строки непосредственно по cutoff. `_special_metadata`, Config и `secondary_splits` duration gap не поддерживают. `include_time_gap` относится к history feature, а не к validation. Исследованные пять исходников побайтно совпадают с frozen ZIP. Поздняя потеря task prose не могла создать уже рассчитанный split; поддерживаемая настройка не была потеряна. При этом inner selection не воспроизводит внешний суточный зазор и может быть оптимистичен из-за близких наблюдений. Это условное предсказание с доступными contemporaneous readings одного дома, не проверка нового дома или неизвестной будущей погоды.

## Наблюдение → действие → обратная связь

Все следующие числа — **внутренняя RMSE, меньше лучше**.

**Off.** Parent `t008_71e298d0` имел 87.240918 и `parse_datetimes=false`. LLM добавил код `time_of_day`; `t009_a40da93f` получил 84.867932. Effective diff содержит только code SHA, utility gain +2.372986. Затем LLM запросил `validate_recipe_pair` против точного родителя. Четыре физических fit на двух temporal-expanding secondary folds дали gains +3.808292/+3.195471; среднее+3.501882, общий tool wall 4.953 s, сумма physical fit elapsed 4.909 s, повторных исполнений/cache refs0. Использована только primary-training часть; это адаптивная диагностика, не unseen confirmation. Результат дошёл до calls 4–5 и цитировался; формального acceptance criterion не было.

Следующая гипотеза сняла log1p: `t010_a991c4bb`87.573052, gain −2.705120 — отвергнута внутренней метрикой. После `inspect_trial` и timeout LLM добавил три pairwise features к t009: `t012_d8515124`85.006620, gain −0.138689. Review правильно признал отсутствие улучшения RMSE, несмотря на отдельные более благоприятные diagnostics. Исходный positive secondary result был вытеснен поздним inspection из calls 6–8; отсутствие в финальном context не означает отрицательного secondary результата.

**On.** LLM предложил циклические sin/cos. `t009_223980d8`87.755539 проиграл t008 на 0.514622; единственный effective diff — generated code. LLM назвал проигрыш и запросил `inspect_trial`. Все 318 символов/11 строк кода с source SHA `97ef56d5e4ec853788455dc0a3d4a92167f6fb3ec28763b9b7199ec3e9e3fe06` дошли byte-exact в calls 4–9. Однако compact experiment recipe в этих payload явно `recipe_complete=false`: полная страница кода не равна полному рецепту.

Calls 4/5/6 предложили один и тот же no-code t008 с `target_transform=none` — уже выполненный `t000_626acf70`, semantic fingerprint `9cbf4d7cca52c0a1`. Три `builtin_duplicate` остановили повторные fit. В следующих payload5/6/7 `recent_proposal_rejections=[]`, отсутствуют этот fingerprint, текст rejection и t000 в visible evidence. Поэтому доказаны повторные предложения и отсутствие явной доставки отказа; **не доказано, что LLM проигнорировал доставленный отказ**. Место потери между graph state и packing этим аудитом не устанавливается.

Позже LLM выбрал встроенного code-bearing `t012_b187ca65`85.899901. Его настоящий parent — `t011_f45b4c60`87.759530, gain +1.859629; это не прямое сравнение кода с t008. Call 7 отключил log1p при прочих равных: `t013_09f636fd`86.817151, gain −0.917250. Call 8 процитировал проигрыш, сохранил log1p и уменьшил min_child_samples40→20: `t014_9ed2ac92`86.103015, gain −0.203114. Последний результат дошёл до review и признан failed. Предположение о «sparsely represented regimes» не проверено по training support: предоставленный RH_1 slice показывает 303/3129 validation rows и высокий residual loss, но не доказывает причину ошибки или редкость training режима.

## Что сохранилось и что не проверено

Ни одна ветвь не запросила `inspect_data`, `inspect_errors`, `ablate_feature_code` или `fitted_transforms`. Для fitted transforms нулевые raw proposals, successful fits и selected weight. On использовал новый доступ к точному коду; off сделал более глубокую paired-проверку существующим инструментом. Этот случай не демонстрирует использование новых преобразований/распределений.

On memory прошла семь integrity checks и во всех calls 3–9 сохранила latest direct-LLM loss с точными parent score/delta. Latest loss сменялся t009→t013→t014. Но adverse-secondary count 0 здесь обусловлен отсутствием secondary fits, а final bounded ledger явно omits 53 adverse primary comparisons; off omits 51. Нельзя назвать это полной памятью всех неудач. Final review принят в обеих ветвях: off 15/on 17 structured claims корректны; это проверка чисел/ID, не свободного рассуждения. Review не менял выбор.

Off selected t017/t009/t015 с весами 0.568/0.252/0.180; все сохранили generated code, LLM ancestry weight 1.0 и direct LLM weight 0.252. On selected t012/t051/t014 с весами 0.5832/0.2358/0.181; t051 без кода, generated-code/LLM-ancestry weight 0.7642, direct LLM 0.181. Первоначально проигравший on-код удержали потомки с другими параметрами; matched ablation именно выбранных рецептов отсутствует, его причинная польза/вред не установлены. Primary code application 37/26 включает 36/25 cached feature applications, а не столько новых генераций или повторных fit.

Каждая ветвь успешно refit все три выбранные модели. По два `refit_publication_rejected` защищали от публикации временного ансамбля с удалёнными ещё не готовыми членами; это не failed refits. Финальная публикация помечена full_data_refit/complete. Значения selection 84.345542 off и 85.679678 on остаются оценками старых **inner predictions**, не качеством full refit на outer. Один seed и разные LLM trajectories не позволяют приписать их разность отдельному toolkit.
