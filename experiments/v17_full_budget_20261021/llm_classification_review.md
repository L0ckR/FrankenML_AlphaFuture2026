# Внутренний аудит LLM: классификация, полный лимит v17

Внешние метки, comparison.json, CSV-предсказания и prediction arrays не открывались. Исходники и runner не изменялись. Это аудит уже знакомой development-задачи; внешнее качество оценивается отдельно.

Архив: 969dc9d68767cdb3f7f5eda2a69f431b7facfd7aaf1fce8adea7e501b0e66210.

MiniMax выполнил 12/12 успешных API-вызовов: 119 309 prompt и 63 706 output tokens, 794.372 с API wall time. Подтверждены четыре LLM-модели, два feature-модуля, три парные проверки (12 дополнительных fit) и три retrieval-вызова. Все 38 structured citations прошли replay по фактам именно отправленных запросов.

| LLM-эксперимент | Родитель → ребёнок: внутренний MacroF1 | Изменение | Вторичная проверка |
|---|---:|---:|---|
| Логарифмическая асимметрия среднего размера пакета | 0.606245 → 0.611398 | +0.005153 | −0.003057 / +0.003283: mixed |
| Proto×service и proto×state для LightGBM | 0.612634 → 0.613888 | +0.001254 | −0.004190 / +0.004547: mixed |
| Те же crosses для XGBoost | 0.614583 → 0.606874 | −0.007709 | Не запрашивалась |
| Три packet/byte ratios для XGBoost | 0.614583 → 0.611499 | −0.003084 | Не запрашивалась |

Во всех четырёх опытах effective diff подтверждает изменение только заявленного набора признаков. Параметры родительской модели сохранены. Код использовал только текущую строку X, сохраняя исходные колонки; первый модуль добавил одну колонку, второй — три.

Наблюдаемый цикл анализа:

1. Call1–3: предложил и закодировал асимметрию; после измеренного прироста сам потребовал paired validation.
2. Call4–6: признал смешанные folds, запросил class diagnostics, затем проверил categorical crosses и снова потребовал paired validation небольшого прироста.
3. Call7–8: проверил лучший primary XGBoost против LGB-crosses. XGBoost оказался хуже на обоих folds (−0.011237 / −0.016592); модель признала это и запросила точный LGB-рецепт.
4. Call9–11: всё же перенёс crosses на исходный XGBoost без явного объяснения смены выбранной базы. После ухудшения отказался от crosses, предложил и выполнил три numeric-признака; они тоже ухудшили primary score.
5. Call12: запросил class diagnostics для решения о class weighting. Это последний разрешённый API-вызов; дальнейшего решения LLM не было. Последующие мутации выполнял встроенный поиск.

Ограничения инструментов и анализа:

- **Retrieval теряет запрошенные данные.** Во всех трёх inspect_trial compactor удалил и candidate, и diagnostics, оставив scalar metadata и hashes. Это воспроизведено чистой функцией на сохранённых результатах. Успешный retrieval не означает, что модель получила нужные class-level данные.
- **Raw diff вводит в заблуждение.** Call9 ошибочно описал предыдущую LGB-ветку как совместное изменение parameters и crosses. Normalized effective diff содержит только crosses; raw params отличаются явным перечислением defaults.
- **Нет бюджета на чтение последнего tool result.** Prompt не показывает remaining API calls/tokens; последний запрос ушёл на inspection без возможности следующего решения.
- **Secondary режим отличается от primary.** В primary conditional-domain weighting активен; на secondary folds он отключился из-за слабого domain signal (AUC .521/.506). Это честные training-only diagnostics, которые не воспроизводят исходный shift.
- Call10 также смешал 150-секундный cap secondary fit с 720-секундным primary cap; на выполнимость этого опыта это не повлияло.

Конечный ансамбль adaptive: внутренний MacroF1 **0.621932**, выбран family_diverse pool. CatBoost: 46%, ExtraTrees: 28%, HistGB: 26%. Вес прямых LLM-рецептов и всех их потомков: **0%**. Это структурное происхождение рецептов; оно не доказывает отсутствие косвенного влияния LLM на поиск.

| Режим | Primary fits | Время | Полные refit |
|---|---:|---:|---:|
| offline | 41/41 | 1588.575 с | 3/3 |
| adaptive | 51/51 | 2704.615 с | 3/3 |

Оба receipt подтверждают технические проверки. Adaptive refit: CatBoost 372/372, ET 400/400, HistGB 384/384; offline: HistGB 192/192, ET 400/400, HistGB 160/160. Все обучены на полном supplied train без validation rows и без усечения по deadline. Дубликатов primary semantic fingerprints, неуспешных primary fit и API/schema ошибок не обнаружено. Одинаковые aggregate scores разных recipes не считаются доказательством одинаковых предсказаний.

Оба поиска завершились событием search_exhausted, оставив часть лимита 10 620 с и 72 trials. Это исчерпание следующего доступного кандидата в ограниченном графе, а не доказанная сходимость качества.

Следующие общие исправления, без изменения замороженного v17: сохранять полный normalized recipe и краткую task-specific диагностику до финального payload; строить changed_components из effective diff; резервировать follow-up API-вызов для tools; показывать фактические applied/fallback условия secondary fits.

Все primary/secondary значения выше относятся к адаптивной development-проверке. Стабильный выигрыш LLM-признаков, уровень Grandmaster/SOTA и рост leaderboard-баллов этим аудитом не установлены.

Решения, per-class изменения, citation replay, refit metadata и SHA256 evidence: [llm_classification_review.json](llm_classification_review.json).
