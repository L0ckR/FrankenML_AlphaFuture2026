"""Render the six completed LLM-loop runs; never compute evaluation metrics.

Only call the plotting command AFTER the development comparison is authorized
and committed. It reads the supplied comparison, the matching inner comparison,
three committed summaries, and six events.jsonl files. No labels, predictions,
datasets, provider logs, production imports, API calls, or model training.

Example (substitute the committed series name):
    python benchmarks/plot_llm_comparison.py \
        --comparison benchmarks/SERIES_development_comparison.json \
        --output docs/llm_comparison.png --data-output validation/llm_plot_data.json

Optional component aggregation consumes EXISTING llm_components.py JSON output:
    python benchmarks/plot_llm_comparison.py --components-only \
        --component regression/offline=validation/regression_offline_components.json \
        --component classification/offline=validation/classification_offline_components.json \
        --components-output validation/llm_component_summary.json

Use all six task/variant entries for a complete component summary. Aggregation
does not manufacture controls, merge different metrics, or infer quality gain
from ensemble weights. --help and AST checks read no experiment evidence.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile


ROOT = Path(__file__).resolve().parents[1]
TASKS = ("regression", "classification")
VARIANTS = ("offline", "legacy", "adaptive")
METRICS = {"regression": "rmse", "classification": "macro_f1"}
LABELS = {
    "offline": "Offline · без LLM",
    "legacy": "Legacy · исходный цикл LLM",
    "adaptive": "Adaptive · новый цикл LLM",
}
SHORT_LABELS = {"offline": "Offline\nбез LLM", "legacy": "Legacy\nисходный цикл", "adaptive": "Adaptive\nновый цикл"}
COLORS = {"offline": "#536579", "legacy": "#C27824", "adaptive": "#087F8C"}
LINESTYLES = {"offline": "--", "legacy": "-.", "adaptive": "-"}
MARKERS = {"offline": "s", "legacy": "D", "adaptive": "o"}
BUDGET_SECONDS = 900.0
FOOTER = (
    "Выборки разработки; прежняя внешняя часть уже использовалась при выборе; "
    "один запуск каждого режима; официальные test labels неизвестны."
)


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _safe_name(value):
    _require(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", value),
             "Некорректный series/tag в сохранённой записи")
    return value


def _read_json(path, sources):
    path = Path(path).resolve()
    raw = path.read_bytes()
    result = json.loads(raw)
    _require(isinstance(result, dict), f"Ожидался объект JSON: {path}")
    sources[str(path)] = hashlib.sha256(raw).hexdigest()
    return result


def _recorded_path(value, root):
    _require(isinstance(value, str) and value, "Не записан путь к run directory")
    path = Path(value)
    path = (root / path).resolve() if not path.is_absolute() else path.resolve()
    _require(path.is_relative_to(root), "Записанный путь выходит за --root")
    return path


def _score(value, task):
    _require(_finite(value) and value >= 0 and (task != "classification" or value <= 1),
             f"Недопустимая сохранённая метрика {METRICS[task]}")
    return float(value)


def submission_curve(events_path, runtime_end, task, sources):
    """Hold each recorded score until the next event, and the last until exit.

    No cumulative-best transformation, interpolation, zero-time score, or metric
    synthesized from a report. A null score is explicitly an unscored write.
    """
    raw = events_path.read_bytes()
    sources[str(events_path)] = hashlib.sha256(raw).hexdigest()
    points, unscored, finished, previous = [], 0, False, -math.inf
    for number, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        event = json.loads(line)
        _require(isinstance(event, dict), f"Неверная строка журнала {number}")
        elapsed = event.get("elapsed_seconds")
        _require(_finite(elapsed) and elapsed >= previous and elapsed >= 0,
                 f"Немонотонное/некорректное время в строке {number}: {events_path}")
        previous = elapsed
        if event.get("event") == "finished":
            finished = True
        if event.get("event") != "submission_written":
            continue
        if event.get("score") is None:
            unscored += 1
            # A later unscored overwrite would invalidate holding a known
            # submission score. Current engine only writes its fallback first.
            _require(not points, "После оценённой submission записана версия без score; нужна явная обработка разрыва")
            continue
        points.append({"elapsed_seconds": float(elapsed), "score": _score(event["score"], task),
                       "source": event.get("source"), "event_line": number})
    _require(finished and points, f"Нужен завершённый журнал с измеренными submission_written: {events_path}")
    _require(_finite(runtime_end) and runtime_end >= previous,
             f"runtime.wall_seconds меньше последнего события: {events_path}")
    return {
        "scored_submission_events": points, "unscored_initial_submissions": unscored,
        "runtime_end_seconds": float(runtime_end), "last_recorded_score": points[-1]["score"],
        "plot_elapsed_seconds": [p["elapsed_seconds"] for p in points] + [float(runtime_end)],
        "plot_scores": [p["score"] for p in points] + [points[-1]["score"]],
    }


def load_plot_data(comparison_path, root=ROOT):
    """Read committed scalar results and event logs after scoring permission."""
    root, comparison_path = Path(root).resolve(), Path(comparison_path).resolve()
    sources = {}
    comparison = _read_json(comparison_path, sources)
    _require(comparison.get("evaluation_scope") == "reused_development_holdout"
             and comparison.get("selection_stage") == "post_outer_development_selection"
             and comparison.get("independent_test") is False
             and comparison.get("previous_outer_was_used_for_release_selection") is True,
             "Нужен committed development_comparison с явным повторным использованием выборки")
    series = _safe_name(comparison.get("series"))
    tags = comparison.get("tags")
    _require(isinstance(tags, list) and len(tags) == len(set(tags)) == 3, "Ожидались ровно три тега")
    tags = [_safe_name(tag) for tag in tags]
    inner_path = comparison_path.parent / f"{series}_inner_comparison.json"
    inner = _read_json(inner_path, sources)
    _require(sources[str(inner_path.resolve())] == comparison.get("pre_outer_comparison_sha256"),
             "Внутреннее сравнение отличается от зафиксированного перед development scoring")
    _require(inner.get("source_sha256") == comparison.get("source_sha256")
             and set(inner.get("tags", [])) == set(tags), "Сравнения относятся к разным исходникам/запускам")

    development_rows = comparison.get("runs", [])
    _require(isinstance(development_rows, list) and len(development_rows) == 6,
             "График требует все шесть завершённых запусков")
    development = {}
    for row in development_rows:
        key = (row.get("task"), row.get("variant"))
        _require(key[0] in TASKS and key[1] in VARIANTS and key not in development,
                 "Повторная либо неизвестная задача/режим в comparison")
        development[key] = row

    rows, common, variants, harnesses = [], None, set(), set()
    for tag in tags:
        summary_path = comparison_path.parent / f"{tag}_summary.json"
        summary = _read_json(summary_path, sources)
        _require(sources[str(summary_path.resolve())] == inner.get("summary_sha256", {}).get(tag),
                 f"Summary {tag} изменился после фиксации внутреннего сравнения")
        _require(summary.get("tag") == tag and summary.get("series") == series
                 and summary.get("pilot") is False
                 and summary.get("source_sha256") == comparison.get("source_sha256"),
                 "Нельзя смешивать пилот, разные series или разные frozen source")
        variant = summary.get("variant")
        _require(variant in VARIANTS and variant not in variants, "Нужны offline, legacy и adaptive ровно по одному")
        variants.add(variant)
        harnesses.add(summary.get("harness_sha256"))
        settings = summary.get("common_settings", {})
        _require(settings.get("seconds") == BUDGET_SECONDS, "Этот рисунок предназначен для общего лимита 900 секунд")
        if common is None:
            common = settings
        _require(settings == common, "В запусках отличаются общие ограничения/настройки")
        runs = summary.get("runs", [])
        _require(len(runs) == 2 and {r.get("task") for r in runs} == set(TASKS), "Summary должен содержать обе задачи")
        for run in runs:
            task = run["task"]
            outer = development[(task, variant)]
            _require(run.get("tag") == outer.get("tag") == tag and run.get("variant") == variant,
                     "Несогласованный tag/variant у результата")
            _require(run.get("status") == "completed" and run.get("completion_passed") is True,
                     f"Запуск {task}/{variant} не прошёл завершение и общие gates")
            _require(run.get("code_sha256") == run.get("code_sha256_after") == comparison.get("source_sha256"),
                     "В течение запуска изменился production source")
            _require(run.get("metric") == outer.get("metric") == METRICS[task], "В задаче записана другая метрика")
            runtime = run.get("runtime", {})
            _require(runtime == outer.get("runtime") and runtime.get("status") == "completed"
                     and runtime.get("returncode") == 0 and runtime.get("budget_seconds") == BUDGET_SECONDS,
                     "Нет согласованной финальной runtime-записи")
            wall = runtime.get("wall_seconds")
            _require(_finite(wall) and 0 <= wall <= BUDGET_SECONDS + .5, "Запуск не попал в общий временной лимит")
            run_directory = _recorded_path(run.get("run_directory"), root)
            events_path = run_directory / "events.jsonl"
            curve = submission_curve(events_path, wall, task, sources)
            expected_hash = run.get("evidence_sha256", {}).get(str(events_path.relative_to(root)))
            _require(expected_hash == sources[str(events_path)], "Журнал отличается от committed evidence")
            internal = _score(run.get("internal_score"), task)
            _require(internal == _score(outer.get("internal_score"), task)
                     and math.isclose(curve["last_recorded_score"], internal, rel_tol=1e-12, abs_tol=1e-12),
                     "Последняя журнальная метрика не совпадает с сохранённым internal_score")
            rows.append({"task": task, "variant": variant, "tag": tag,
                         "run_directory": str(run_directory), "metric": METRICS[task],
                         "development_score": _score(outer.get("development_score"), task),
                         "development_rows": outer.get("development_rows"),
                         "selection_eligible": outer.get("selection_eligible"), "curve": curve})
    _require(len(harnesses) == 1 and None not in harnesses, "Разные/неизвестные harness SHA")
    rows.sort(key=lambda r: (TASKS.index(r["task"]), VARIANTS.index(r["variant"])))
    return {
        "schema_version": 1, "series": series, "source_sha256": comparison.get("source_sha256"),
        "run_count": len(rows), "common_budget_seconds": BUDGET_SECONDS, "common_settings": common,
        "evaluation_scope": "reused_development_holdout", "independent_test": False,
        "pre_outer_selected_variant": comparison.get("pre_outer_selected_variant"),
        "post_outer_selected_variant": comparison.get("selected_variant"), "runs": rows,
        "anytime_definition": "Только score и elapsed_seconds событий submission_written; последняя известная метрика удерживается до runtime.wall_seconds. До первой оценки линии нет. Refit наследует метрику внутреннего выбора; качество его новых предсказаний на внутренней части здесь не измеряется.",
        "footer": FOOTER, "sources_sha256": sources,
    }


def render_plot(data, output, dpi=180):
    """Standalone research PNG; matplotlib is imported only for rendering."""
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "frankenml-matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "figure.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#CBD5E1",
        "axes.labelcolor": "#334155", "xtick.color": "#475569", "ytick.color": "#475569",
        "text.color": "#0F172A", "savefig.facecolor": "white",
    })
    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.8))
    fig.subplots_adjust(left=.085, right=.975, top=.785, bottom=.16, hspace=.60, wspace=.27)
    version = re.search(r"(?:^|_)(v\d+)(?:_|$)", data.get("series", ""))
    name = "FrankenML " + version.group(1) if version else "FrankenML"
    fig.text(.085, .958, name + ": три режима при одинаковом бюджете", fontsize=23, weight="bold")
    fig.text(.085, .917, "900 с на запуск · 6 запусков: 2 задачи × 3 режима · одинаковые данные и ML-бэкенд",
             fontsize=12, color="#475569")

    for column, task in enumerate(TASKS):
        upper, lower = axes[0, column], axes[1, column]
        rows = [row for row in data["runs"] if row["task"] == task]
        regression = task == "regression"
        metric_title = "RMSE ↓ — меньше лучше" if regression else "Macro F1 ↑ — больше лучше"
        upper.set_title(("А. Регрессия" if regression else "Б. Классификация") + " · внутренний выбор",
                        loc="left", fontsize=13.2, weight="bold", pad=13)
        upper.set_ylabel(metric_title)
        for row in rows:
            variant, curve = row["variant"], row["curve"]
            upper.step(curve["plot_elapsed_seconds"], curve["plot_scores"], where="post",
                       color=COLORS[variant], linestyle=LINESTYLES[variant], linewidth=2.25,
                       label=LABELS[variant], alpha=.95)
            upper.scatter([curve["runtime_end_seconds"]], [curve["last_recorded_score"]],
                          marker=MARKERS[variant], color=COLORS[variant], s=44,
                          zorder=5, edgecolor="white", linewidth=.65)
        upper.set_xlim(0, max(BUDGET_SECONDS, max(row["curve"]["runtime_end_seconds"] for row in rows)))
        upper.set_xticks([0, 180, 360, 540, 720, 900])
        upper.set_xlabel("Секунды от запуска; маркер — завершение процесса")
        upper.yaxis.set_major_locator(MaxNLocator(5))
        upper.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}" if regression else "{x:.3f}"))
        upper.margins(y=.13)

        lower.set_title(("В. Регрессия" if regression else "Г. Классификация") + " · выборка разработки",
                        loc="left", fontsize=13.2, weight="bold", pad=13)
        scores = [row["development_score"] for row in rows]
        bars = lower.bar(range(3), scores, width=.59, color=[COLORS[row["variant"]] for row in rows],
                         edgecolor="white", linewidth=.8)
        lower.bar_label(bars, labels=[f"{score:.6f}" for score in scores], padding=6, fontsize=11.5, weight="bold")
        lower.set_xticks(range(3), [SHORT_LABELS[row["variant"]] for row in rows])
        lower.tick_params(axis="x", length=0, pad=8)
        lower.set_ylabel(metric_title)
        lower.set_ylim(0, max(1.0, max(scores) * 1.18) if regression else 1.05)
        lower.yaxis.set_major_locator(MaxNLocator(5))
        lower.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}" if regression else "{x:.2f}"))
        for axis in (upper, lower):
            axis.grid(axis="y", color="#E2E8F0", linewidth=.75)
            axis.set_axisbelow(True)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.078, .884),
               frameon=False, ncol=3, handlelength=3, columnspacing=2.5, fontsize=11.2)
    fig.text(.085, .825, "Вверху: метрика выбора из записей submission_written; линия продолжается только до фактического завершения.",
             fontsize=10.2, color="#64748B")
    fig.text(.085, .099, "Выборки разработки; прежняя внешняя часть уже использовалась при выборе;", fontsize=10.3, color="#475569")
    fig.text(.085, .075, "один запуск каждого режима; официальные test labels неизвестны.", fontsize=10.3, color="#475569")
    fig.text(.085, .045, "Внутренние оценки используются адаптивно; столбцы — сохранённые development_score. Повторов и доверительных интервалов нет.",
             fontsize=9.7, color="#64748B")
    output = Path(output).resolve()
    _require(output.suffix.lower() == ".png", "--output должен оканчиваться на .png")
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".llm-comparison-", suffix=".png", dir=output.parent)
    os.close(descriptor)
    try:
        fig.savefig(temporary, dpi=dpi, format="png", metadata={"Title": "FrankenML LLM development comparison",
                    "Description": FOOTER, "Source": json.dumps(data["sources_sha256"], ensure_ascii=False)})
        os.replace(temporary, output)
    finally:
        plt.close(fig)
        Path(temporary).unlink(missing_ok=True)


def aggregate_existing_components(files):
    """Aggregate saved analyses keyed by 'task/variant'; do not rerun analyses."""
    sources, rows, seen_runs = {}, [], set()
    for key, path in sorted(files.items()):
        parts = key.split("/")
        _require(len(parts) == 2 and parts[0] in TASKS and parts[1] in VARIANTS,
                 "Ключ --component должен иметь вид regression/offline")
        task, variant = parts
        source = _read_json(path, sources)
        _require(source.get("analyzer") == "frankenml.llm_components.v1"
                 and source.get("evaluation_scope") == "recorded_internal_validation_only",
                 "Ожидался сохранённый результат llm_components.py")
        _require(source.get("task_type") == task and source.get("metric") == METRICS[task],
                 "Задача/метрика component-файла не совпадает с явной подписью")
        run_directory = source.get("run_directory")
        _require(isinstance(run_directory, str) and run_directory not in seen_runs,
                 "Один run directory нельзя учитывать повторно")
        seen_runs.add(run_directory)
        _require(variant != "offline" or source.get("legacy_offline_evidence") is True,
                 "У component-файла нет явного подтверждения offline")
        activity = source.get("llm_activity_reported") or {}
        if variant != "offline":
            _require(activity.get("loop") == variant, "Режим component-файла не совпадает с явной подписью")
        groups = source.get("by_origin", {})
        llm = groups.get("llm", {})
        ensemble = source.get("ensemble", {})
        comparisons = source.get("parent_comparisons", {})
        strict = comparisons.get("pairs", [])
        conditional = comparisons.get("configuration_matched_with_nonbinding_time_caps", [])
        _require(len(strict) == comparisons.get("count") and len(conditional) == comparisons.get("conditional_count"),
                 "Число matched comparisons не совпадает с сохранёнными парами")
        rows.append({
            "task": task, "variant": variant, "run_directory": run_directory,
            "source_component_file": str(Path(path).resolve()), "trial_count": source.get("trial_count"),
            "by_origin": groups, "llm_executed_ideas": source.get("llm_executed_ideas"),
            "llm_distinct_executed_recipes": source.get("llm_distinct_executed_recipes"),
            "llm_generated_feature_applications_to_trained_models": llm.get("feature_applications_to_trained_models"),
            "ensemble": {key: ensemble.get(key) for key in (
                "status", "weights_by_origin", "llm_weight", "generated_feature_weight",
                "recorded_llm_program_weight", "llm_weight_with_confirmed_full_refit")},
            "parent_comparisons": {"status": comparisons.get("status"), "strict_count": len(strict),
                "strict_pairs": strict, "conditional_count": len(conditional),
                "configuration_matched_with_nonbinding_time_caps": conditional,
                "unmatched_llm_candidates": comparisons.get("unmatched_llm_candidates", [])},
        })
    rows.sort(key=lambda r: (TASKS.index(r["task"]), VARIANTS.index(r["variant"])))
    count_fields = ("trial_count", "llm_executed_ideas", "llm_distinct_executed_recipes",
                    "llm_generated_feature_applications_to_trained_models")
    for row in rows:
        _require(all(isinstance(row[field], int) and not isinstance(row[field], bool) and row[field] >= 0
                     for field in count_fields), "Отсутствует или некорректен сохранённый component-счётчик")
    totals = {field: sum(row[field] for row in rows) for field in count_fields}
    totals["sum_within_run_distinct_executed_recipes"] = totals.pop("llm_distinct_executed_recipes")
    totals.update(strict_parent_comparisons=sum(row["parent_comparisons"]["strict_count"] for row in rows),
                  conditional_parent_comparisons=sum(row["parent_comparisons"]["conditional_count"] for row in rows))
    expected = {f"{task}/{variant}" for task in TASKS for variant in VARIANTS}
    return {
        "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_scope": "recorded_internal_validation_only", "run_count": len(rows),
        "complete_six_run_matrix": set(files) == expected, "missing_runs": sorted(expected - set(files)),
        "totals": totals, "runs": rows, "quality_delta_due_to_llm": None,
        "interpretation": "Суммируются только счётчики сохранённых анализов. Distinct recipes суммируются внутри запусков, не означают уникальность между запусками. Веса относятся к отдельным ансамблям и не суммируются в прирост качества. Строгие и условные пары сохранены отдельно; parent_id, HTTP-ответ и feature_request сами по себе не доказывают вклад. Generated-feature счётчики относятся к Python-модулям, не ко всем структурным feature toggles. Причинная либо независимая оценка не выводится.",
        "sources_sha256": sources,
    }


def _write_json(path, payload):
    path = Path(path).resolve()
    _require(path.suffix.lower() == ".json", "Путь JSON-вывода должен оканчиваться на .json")
    _require(str(path) not in payload.get("sources_sha256", {}), "Нельзя перезаписывать исходный evidence-файл")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".llm-plot-data-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="PNG 2×2 для шести завершённых запусков offline/legacy/adaptive. Только сохранённые метрики; запускать после разрешённого development scoring.")
    parser.add_argument("--comparison", type=Path, help="Committed SERIES_development_comparison.json; tags определяют три summary рядом")
    parser.add_argument("--root", type=Path, default=ROOT, help="Корень проекта для относительных run_directory из summary")
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "llm_comparison.png", help="Итоговый standalone PNG")
    parser.add_argument("--data-output", type=Path, help="Необязательный JSON точек, столбцов и SHA источников")
    parser.add_argument("--dpi", type=int, default=180, help="Разрешение PNG, по умолчанию 180 dpi")
    parser.add_argument("--component", action="append", default=[], metavar="TASK/VARIANT=JSON", help="Уже созданный JSON llm_components.py; повторить для нужных запусков")
    parser.add_argument("--components-output", type=Path, help="Отдельный JSON сводки component-анализов")
    parser.add_argument("--components-only", action="store_true", help="Только агрегировать component JSON; comparison и журналы не читать, PNG не строить")
    args = parser.parse_args(argv)
    if not args.components_only and args.comparison is None:
        parser.error("Для PNG требуется --comparison после завершения и фиксации development scoring")
    if args.components_only and (args.comparison is not None or args.data_output is not None):
        parser.error("--components-only не принимает --comparison/--data-output")
    if bool(args.component) != bool(args.components_output) or (args.components_only and not args.component):
        parser.error("--component и --components-output нужны вместе")
    if not 72 <= args.dpi <= 600:
        parser.error("--dpi должен быть от 72 до 600")
    components = {}
    for entry in args.component:
        key, separator, value = entry.partition("=")
        if not separator or not value or key in components:
            parser.error("Повторный/неверный --component; нужен TASK/VARIANT=JSON")
        components[key] = Path(value)
    try:
        data = load_plot_data(args.comparison, args.root) if not args.components_only else None
        aggregate = aggregate_existing_components(components) if components else None
        if data is not None and aggregate is not None:
            run_index = {(r["task"], r["variant"]): r["run_directory"] for r in data["runs"]}
            _require(all(Path(row["run_directory"]).resolve() == Path(run_index[(row["task"], row["variant"])])
                         for row in aggregate["runs"]), "Component-файл относится к другому запуску, чем график")
        if data is not None:
            render_plot(data, args.output, args.dpi)
            if args.data_output:
                _write_json(args.data_output, data)
            print(f"PNG: {args.output.resolve()}; 6 запусков; общий лимит 900 с; повторно используемые выборки разработки.")
        if aggregate is not None:
            _write_json(args.components_output, aggregate)
            print(f"Components JSON: {args.components_output.resolve()}; запусков: {aggregate['run_count']}; подтверждённых LLM-идей: {aggregate['totals']['llm_executed_ideas']}. Веса не являются приростом качества.")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"Ошибка: {exc}\n")


if __name__ == "__main__":
    main()
