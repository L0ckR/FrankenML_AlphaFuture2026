# Независимое ревью сериализации evidence для v19_rev1

**Вывод: блокеров в заявленном минимальном исправлении не найдено.** Две правки устраняют подтверждённую raw-diagnostics ошибку до planner HTTP: canonical memory JSON использует тот же `frankenml_journal.json_default`, что и журнал, а producer `metric_summary` возвращает обычные `int` для обоих индексов largest_confusions. Изменений моделей, разбиений или алгоритма подсчёта метрики нет.

Прочитаны отдельный patch, verification metadata, расследование, staged source и восемь focused tests. Проверены отсутствие цикла импортов, сохранение `sort_keys`, компактных separators, UTF-8/ensure_ascii и строгого `allow_nan=False`. Для обычных Python JSON-значений canonical bytes остаются прежними. NumPy scalar/array и Path следуют существующему контракту журнала; произвольный `default=str`, подавление ошибок или новая permissive-конвертация не добавлены. Producer меняет только представление целочисленных индексов, а не порядок/значения confusion counts.

Повторная независимая проверка, CPU 0 и числовые threads=1:

- **8/8 tests PASS**, unittest runtime **0.132 секунды**. Включён настоящий `metric_summary` → raw successful record → `Planner.propose` → context/archive → `_chat`; подменён только transport, отдельно для toolkit off/on.
- Canonical JSON и archive hashes совпадают для raw NumPy-containing записей и их journal roundtrip; входная запись не нормализуется мутацией. Bool, int, float и строка сохраняют различные JSON-представления. NaN/±Inf и неподдерживаемые object/complex по-прежнему вызывают исключение; ошибочные memory-записи не достигают mock provider.
- Дополнительно повторён transport-путь с обычным исправленным producer: confusion indices доставлены числами, persisted archive соответствует переданному SHA. Подмешивание legacy `np.int64` в эти поля после producer также перестало ломать memory hash и достигает mock transport.
- Все заявленные staged source/test/patch SHA совпали с verification metadata. Все **34 baseline source SHA** прежние; три файла отдельного atomic-removal patch не изменились. Совместный `git apply --check` обоих независимых patches проходит.

Есть важная граница результата. Более широкое утверждение «любой вручную подмешанный legacy NumPy scalar остаётся числом во всём LLM payload» **не подтверждено**: при возврате старых `np.int64` confusion indices после исправленного producer существующий wire-compactor превращает их в строки, хотя archive hash уже корректен. Именно поэтому producer-side `int(...)` является содержательной частью этого патча. Реальный исправленный `metric_summary` путь доставляет числовые индексы; это не основание расширять текущий патч до переписывания всего wire serializer. Canonical-hash совместимость также предполагает прежний контракт строковых ключей evidence records и поддерживаемых журналом значений.

Локальные проверки не используют настоящие модели, API, данные задачи, предсказания или evaluator labels. Незавершённые case directories не читались. Полный candidate suite, новый freeze и отдельная полная серия должны выполняться владельцем протокола после этого ревью. Никаких выводов о качестве исправленной модели или универсальной корректности LLM из этих тестов не следует.

| Проверенный артефакт | SHA256 |
|---|---|
| Staged frankenml_evidence_memory.py | `08e7011affbe83143f5cf0cf9badf08277ccc2a39f3cb902216b6b4133fbb33c` |
| Staged frankenml_metrics.py | `deb7af9dc90d47c9101f41d1cdc4a5919f427c29c2b36b81d9e97802062fa5c3` |
| Focused serialization test | `5d37595059f75b3bbc45a80fca4c0b7754385af651fbb939938e808f69b39f0a` |
| Serialization patch | `b6f5ea82a16546ed6c4c5356da488c5303d131736c674427380e521fdf413377` |
