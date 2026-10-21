"""Join completed comparison evidence without changing the frozen selection."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT / "benchmarks" / name).read_text())


def main():
    frozen = read("freeze.json")
    components = read("component_analysis.json")
    outer = read("outer_results.json")
    release = read("release_selection.json")
    selected = frozen["selected_tag"]
    if selected != components["local_selection"]["recommended_tag"]:
        raise ValueError("Frozen choice differs from the predeclared internal selection rule")
    outer_by_key = {(row["tag"], row["task"]): row for row in outer}
    component_by_key = {(row["tag"], row["task"]): row for row in components["runs"]}
    expected = {(tag, kind) for tag in frozen["tags"] for kind in ("regression", "classification")}
    if set(outer_by_key) != expected or set(component_by_key) != expected or len(outer) != len(expected):
        raise ValueError("Incomplete or duplicated comparison artifacts")
    rows = []
    for internal in frozen["selection_evidence"]:
        key = (internal["tag"], internal["task"])
        final = outer_by_key[key]
        component = component_by_key[key]
        if internal["runtime"]["status"] != "completed" or internal["runtime"]["returncode"] != 0:
            raise ValueError("An incomplete run cannot enter the final table")
        if not math.isclose(component["selection_stages"]["postprocessed_score"], internal["internal_score"], abs_tol=1e-10):
            raise ValueError("Internal score differs between evidence artifacts")
        if final["selected_before_reveal"] != (key[0] == selected):
            raise ValueError("Outer result mislabels the frozen policy")
        rows.append({
            "tag": key[0], "policy": internal["policy"], "task": key[1],
            "metric": final["metric"], "selected_before_outer_reveal": key[0] == selected,
            "selected_for_final_release_after_outer": key[0] == release["selected_tag"],
            "internal_score": internal["internal_score"], "outer_score": final["score"],
            "internal_first_control": component["first_lightgbm_control"]["score"],
            "internal_best_single": internal["single_model_score"],
            "internal_convex_ensemble": component["selection_stages"]["convex_ensemble_score"],
            "postprocess_applied": component["selection_stages"]["postprocess_applied"],
            "outer_rows": final["rows"], "runtime": internal["runtime"],
            "first_submission_seconds": internal["first_submission_seconds"],
            "trials_attempted": internal["attempts"], "trials_successful": internal["successful_trials"],
            "selected_models": component["selection_stages"]["members"],
            "refit": component["refit"],
        })
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": frozen["source_sha256"], "selected_tag": selected,
        "release_selection": release,
        "freeze_created_utc": frozen["created_utc"],
        "selection_rule": components["local_selection"],
        "runtime_llm_tested": False, "official_score": None,
        "quality_scope": "Nested public-TRAIN holdout. Graph selected before reveal; final portfolio selected after reveal, so outer is development selection for the release. No organizer-test labels or leaderboard calls.",
        "public_benchmark_budget": {"seconds_per_task": 600, "max_trials_per_task": 12,
                                    "threads": 8, "memory_limit_mb": 6500, "seed": 2026},
        "rows": rows,
    }
    full_path = ROOT / "benchmarks/full_public_results.json"
    if full_path.exists():
        full = read("full_public_results.json")
        if full["selected_tag"] != release["selected_tag"] or full["code_sha256"] != release["source_sha256"]:
            raise ValueError("Full-public run does not use the final release selection")
        result["full_public_runs"] = full
    output = ROOT / "benchmarks/final_comparison.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "rows": len(rows), "selected": selected}, ensure_ascii=False))


if __name__ == "__main__":
    main()
