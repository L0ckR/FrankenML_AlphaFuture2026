"""Render measured INTERNAL quality against elapsed execution time.

Reads only frozen summaries and event logs. No training, labels or outer scores.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"portfolio": "#C57222", "greedy": "#7964BC", "graph": "#087F8C"}
LABELS = {"portfolio": "Портфель", "greedy": "Жадный поиск", "graph": "Граф экспериментов"}


def main():
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "frankenml-matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    frozen = json.loads((ROOT / "benchmarks/freeze.json").read_text())
    rows = frozen["selection_evidence"]
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#CBD5E1", "axes.labelcolor": "#334155",
        "xtick.color": "#64748B", "ytick.color": "#64748B",
        "text.color": "#0F172A", "figure.facecolor": "#FFFFFF",
    })
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.5))
    fig.subplots_adjust(left=.075, right=.975, top=.75, bottom=.25, wspace=.27)
    fig.text(.075, .94, "FrankenML: качество и время поиска", fontsize=21, weight="bold")
    fig.text(.075, .875, "Одинаковые данные, код и лимиты • 8 CPU • до 600 секунд и 12 попыток на задачу",
             fontsize=11.5, color="#475569")
    for axis, kind in zip(axes, ("regression", "classification")):
        parts = [row for row in rows if row["task"] == kind]
        for row in parts:
            run_directory = Path(row["run_directory"])
            if not run_directory.is_absolute():
                run_directory = ROOT / run_directory
            events = [json.loads(line) for line in (run_directory / "events.jsonl").read_text().splitlines()]
            points = [(event["elapsed_seconds"], event["score"]) for event in events
                      if event.get("event") == "submission_written" and event.get("score") is not None]
            points.append((row["runtime"]["wall_seconds"], row["internal_score"]))
            x, y = zip(*points)
            policy = row["policy"]
            axis.step(x, y, where="post", color=COLORS[policy], linewidth=2.3,
                      label=LABELS[policy], alpha=.95)
            axis.scatter([x[-1]], [y[-1]], color=COLORS[policy], s=37, zorder=4,
                         edgecolor="white", linewidth=.7)
        axis.set_title("Регрессия · RMSE ↓" if kind == "regression" else "Классификация · Macro F1 ↑",
                       loc="left", fontsize=13, weight="bold", pad=14)
        axis.set_xlabel("Секунды от запуска")
        axis.yaxis.set_major_locator(MaxNLocator(5))
        axis.grid(axis="y", color="#E2E8F0", linewidth=.7)
        axis.set_axisbelow(True)
        axis.set_xlim(left=0)
        axis.margins(y=.14)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(.065, .12),
               frameon=False, ncol=3, handlelength=2.5, columnspacing=2.5)
    fig.text(.075, .085, "Показана внутренняя метрика выбора, включая ансамбль; её нельзя считать независимой оценкой.",
             fontsize=9.5, color="#64748B")
    fig.text(.075, .045, "Все кривые — ML-поиск без вызовов Qwen. Источник: журналы шести завершённых запусков, seed 2026.",
             fontsize=9.5, color="#64748B")
    output = ROOT / "docs/anytime_comparison.png"
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
