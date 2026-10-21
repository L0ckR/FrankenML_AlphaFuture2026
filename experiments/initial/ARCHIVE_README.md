# Содержимое исследовательского архива

Выполняйте команды из корня распакованного архива. Относительная структура
benchmarks/work и data сохранена, поэтому внутренний анализ не требует
редактирования путей. README.md описывает установку окружения и новый запуск.

Исходные train/test/data_dictionary/sample_submission CSV не включены;
скачайте их по ссылкам docs/sources.md. Описания task.md, итоговые submissions
и измеренные run-артефакты сохранены. Повторное обучение выполняйте в отдельной
копии, чтобы сохранить исходные доказательства.

Пересчёт внутренних сравнений без обучения и без чтения outer:

    python benchmarks/analyze_components.py --tags eval_portfolio eval_greedy eval_graph --output ../internal_components_recomputed.json

Независимая проверка целостности из другого каталога:

    PYTHONDONTWRITEBYTECODE=1 python benchmarks/verify_evidence.py . --output ../verification_check.json

Явно разрешённый пересчёт уже раскрытых внешних метрик:

    PYTHONDONTWRITEBYTECODE=1 python benchmarks/verify_evidence.py . --score-outer --output ../verification_with_outer.json

Новые отчёты записываются за пределами архива; окружение Python для проверки
также удобнее создать вне него. Это сохраняет инвентарь зафиксированных файлов.

Для benchmark.py score_outer нужны материализованные development CSV, которых
в архиве нет. Verifier проверяет сохранённые предсказания и sealed-ответы без
исходных CSV. Исходный pre-outer freeze выбрал eval_graph. Последующий релиз
portfolio выбран после просмотра outer: этот outer уже служил выбору релиза
и не является независимой оценкой его качества. Различие записано в
benchmarks/release_selection.json. Исходники экспериментов сохранены отдельно
в benchmarks/frozen_source; корневые исходники относятся к релизу.
Для повтора точной версии экспериментальной серии создайте отдельный рабочий
каталог с solution.py и frankenml из benchmarks/frozen_source, перенесите туда
скрипты benchmarks, тесты и requirements.txt и подготовьте исходные CSV по README.

ML-модели и временные обучающие pickle исключены. Пути request.json к удалённым
входам остаются сведениями об исполнении; отдельный trial_program.py требует
восстановления данных. Для воспроизведения поиска используйте solution.py,
записанные конфигурации и версии зависимостей.

release_manifest.json содержит исходный и архивный SHA256 каждого payload-файла.
Корень проекта заменён на '.' в JSON, JSONL, журналах и документации; пути
окружения вне проекта могут оставаться сведениями об исходной системе.
source_artifacts_sha256 из отчёта анализа относятся к исходным байтам;
archive_sha256 в manifest — к переносимым копиям после нормализации.

Сборка --preverify предназначена для первоначальной проверки. Финальная
сборка требует passed evidence_verification.json с пересчётом outer и тем же
payload_sha256. Сам manifest и verification JSON исключены из payload-хеша,
чтобы добавить подтверждение без циклического хеша.
