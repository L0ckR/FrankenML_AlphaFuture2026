# Followup: обязательный факт итогового review

Статус: **неприменённая изолированная поправка** поверх первоначального rejection-feedback patch. Исходный patch, его 71 тест и первый review сохранены без изменений. Production, архивы, runner и протокол этим заданием не изменялись.

Дополнительный независимый probe выявил регрессию: 8k/toolkit-off, длинный parser rejection, более ранняя execution failure и более поздний успешный, но проигравший родителю LLM trial. Первоначальный patch добавлял feedback в контекст, тот пересекал порог сжатия; упаковщик удалял `parent_comparisons`, предполагая, что сравнение продублировано в `research_memory`. В toolkit-off этой памяти нет. Поэтому required `trial_02` оставался видимым через tool reference, но его единственный доступный измеренный факт исчезал. Review честно отклонялся как `required_evidence_unavailable`; ослаблять validator нельзя.

Меняется только `frankenml_context.py`:

- При отсутствии `research_memory` оставшиеся компактные parent comparisons не удаляются этим шагом уплотнения.
- Для уже требуемых review IDs от удаления из списка facts защищаются `parent_comparison.parent_id` и `parent_comparison.utility_delta` наряду с существующими score/status/failure fields.

Факты по-прежнему создаются только из фактически отправляемых полей. История не пересканируется, отсутствующие значения не реконструируются, reference ID не превращается в выдуманный score. Search, admission, модели и review validator не меняются.

В [before_matrix.json](before_matrix.json) проблемный контекст — 5850 символов, `rejected_evidence`, missing `trial_02`. В [after_matrix.json](after_matrix.json) — 6167 символов, `accepted`, missing IDs нет, сохранён действительный parent delta −0.09. Остальные семь комбинаций 8k/18k × toolkit off/on × feedback off/on имеют прежние размеры; required coverage проходит во всех восьми. Точные страницы generated code и их SHA проверяются без исполнения кода.

**Известное прежнее ограничение сохранено:** в этой дополнительной синтетической fixture toolkit-on/8k уже давал 8054 символа без rejection и 8010 с rejection. Эти размеры не увеличились; не объявляем их соблюдением 8k. В той же границе `bad:status` может отсутствовать в facts, хотя объект последней ошибки доставлен. Новые tests явно проверяют отсутствие ухудшения этой границы. При штатных 18k все четыре комбинации укладываются в лимит; при toolkit-off/8k обе тоже укладываются. Расширение общего упаковщика сюда не включено.

[verification.json](verification.json): **73 теста PASS** (11 rejection, 28 context, 31 evidence, 3 coder-semantic). Два новых теста используют mock SDK и синтетическую metadata; обучения, API, реальных arrays и outer scores нет. Отдельный test проверяет сохранение required comparison facts именно при pruning списка scalar facts. Транспортная проверка не является подтверждением качества анализа LLM.

Неприменённый [required_comparison_coverage.patch](required_comparison_coverage.patch) включает один source-файл и новый test. SHA-256: `42c77c97cb5b816245670bb40998a3674981fc3c7092fdc3c7b899ac7b526273`; `git apply --check` проходит против первоначально интегрированного patch. SHA итогового candidate `frankenml_context.py`: `2cfc97575e62465537d08610e1584d57b4abb44d32f0fb774d7cf80ddc8db7f7`.

Воспроизведение матрицы, без API и моделей:

```bash
taskset -c 0 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python experiments/v19_interface_fix/rejection_feedback/review_coverage_followup/capture_review_matrix.py \
  --source-root .local_setup/v19_feedback_candidate --output /tmp/review_coverage.json
```

Завершённые quality metrics v19_rev1 не относятся ни к первоначальному feedback patch, ни к этому followup.
