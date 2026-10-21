# Проверка агента с LLM на новых задачах

Замороженный архив: `6398329d5c931e528656257d1dc2f2d0b5913c928c08b23c780e63599b2e765e`. Все значения прочитаны из сохранённых результатов; новых обучений и оценок нет.

Положительная Δ означает улучшение LLM относительно указанного сравнения. Reference — заранее выбранный независимый основной метод.

| Задача | Тип | Метрика | Без LLM | LLM | Δ к offline ↑ | Reference | Δ к reference ↑ | Проверки |
|---|---|---|---:|---:|---:|---:|---:|---|
| airfoil | regression | rmse | 1.284223 | 1.192385 | +0.091838 | 1.274378 | +0.081993 | PASS |
| drybean | classification | log_loss | 0.185996 | 0.182634 | +0.003362 | 0.192807 | +0.010172 | PASS |
| energy | regression | rmse | 0.306744 | 0.302578 | +0.004166 | 0.292776 | -0.009802 | PASS |
| movielens_rank | ranking | ndcg_at_10 | 0.675693 | 0.673919 | -0.001773 | 0.679972 | -0.006053 | PASS |
| optdigits_cluster | clustering | silhouette | 0.128808 | 0.131153 | +0.002346 | 0.130191 | +0.000963 | PASS |
| sentiment | classification_with_text | roc_auc | 0.906377 | 0.906377 | +0.000000 | 0.906399 | -0.000022 | FAIL; см. причины |
| shuttle_anomaly | anomaly_detection | roc_auc | 0.993403 | 0.993403 | +0.000000 | 0.841185 | +0.152218 | PASS; LLM выключен |
| spambase | classification | roc_auc | 0.988570 | 0.988925 | +0.000354 | 0.989079 | -0.000154 | PASS |

Свидетельства работы LLM и происхождение финального ансамбля:

| Задача | API успешно / попыток | LLM fits | Изменённый код: fits / SHA | Feedback trials | Токены input / output | Вес direct LLM | Вес LLM-кода | Вес любого LLM происхождения |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| airfoil | 5 / 5 | 2 | 2 / 2 | 5 | 31529 / 25473 | 0.000 | 0.626 | 0.626 |
| drybean | 5 / 5 | 4 | 4 / 1 | 6 | 37683 / 27384 | 0.000 | 0.935 | 0.935 |
| energy | 6 / 6 | 5 | 5 / 1 | 7 | 51392 / 25767 | 0.000 | 0.935 | 0.935 |
| movielens_rank | 6 / 7 | 5 | 5 / 1 | 10 | 48675 / 22766 | 1.000 | 1.000 | 1.000 |
| optdigits_cluster | 4 / 5 | 3 | 0 / 0 | 9 | 39998 / 22202 | 0.000 | 0.000 | 1.000 |
| sentiment | 5 / 5 | 0 | 0 / 0 | 4 | 19481 / 25842 | 0.000 | 0.000 | 0.000 |
| shuttle_anomaly | 0 / 0 | 0 | 0 / 0 | 0 | 0 / 0 | 0.000 | 0.000 | 0.000 |
| spambase | 6 / 6 | 4 | 4 / 1 | 5 | 53636 / 28847 | 0.500 | 0.500 | 0.500 |

Веса происхождения пересекаются. Builtin-потомок с кодом, который создала LLM, не теряется из учёта; происхождение само по себе не доказывает прирост качества.

Сравнение по семействам задач (только валидные пары с включённой LLM; шкалы метрик не смешиваются):

- anomaly_detection: 0 валидных пар; победы / равенства / ухудшения: 0 / 0 / 0.
- classification: 2 валидных пар; победы / равенства / ухудшения: 2 / 0 / 0.
- classification_with_text: 0 валидных пар; победы / равенства / ухудшения: 0 / 0 / 0.
- clustering: 1 валидных пар; победы / равенства / ухудшения: 1 / 0 / 0.
- ranking: 1 валидных пар; победы / равенства / ухудшения: 0 / 0 / 1.
- regression: 2 валидных пар; победы / равенства / ухудшения: 2 / 0 / 0.

Вторичные независимые методы — диагностические результаты, основной метод по ним не переизбирается:

| Задача | Метод | Роль | Внешняя метрика |
|---|---|---|---:|
| airfoil | catboost_8 | основной, выбран до outer | 1.274378 |
| drybean | catboost_6 | основной, выбран до outer | 0.192807 |
| energy | catboost_6 | основной, выбран до outer | 0.292776 |
| movielens_rank | lightgbm | основной, выбран до outer | 0.679972 |
| movielens_rank | catboost | вторичный, diagnostic only | 0.676121 |
| optdigits_cluster | kmeans_standard_k10 | вторичный, diagnostic only | 0.136016 |
| optdigits_cluster | kmeans_robust_k10 | вторичный, diagnostic only | 0.061425 |
| optdigits_cluster | kmeans_log_standard_k10 | основной, выбран до outer | 0.130191 |
| optdigits_cluster | gmm_diag_standard_k10 | вторичный, diagnostic only | 0.049643 |
| optdigits_cluster | gmm_full_standard_k10 | вторичный, diagnostic only | 0.075080 |
| sentiment | word_nb_svm | основной, выбран до outer | 0.906399 |
| shuttle_anomaly | isolation_forest | вторичный, diagnostic only | 0.993966 |
| shuttle_anomaly | lof | вторичный, diagnostic only | 0.583910 |
| shuttle_anomaly | ecod_inductive | вторичный, diagnostic only | 0.989644 |
| shuttle_anomaly | if_lof_rank | основной, выбран до outer | 0.841185 |
| shuttle_anomaly | if_lof_ecod_rank | вторичный, diagnostic only | 0.922187 |
| spambase | catboost_8 | основной, выбран до outer | 0.989079 |

Ошибки и неполные проверки:

- airfoil / adaptive: failed trials=1, API errors=0; детали сохранены в JSON.
- movielens_rank / adaptive: failed trials=0, API errors=1; детали сохранены в JSON.
- optdigits_cluster / adaptive: failed trials=1, API errors=1; детали сохранены в JSON.
- sentiment / adaptive: llm_mode_evidence, novel_llm_candidate_trained
- sentiment / adaptive: failed trials=2, API errors=0; детали сохранены в JSON.
- spambase / reference: failed candidates=2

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
