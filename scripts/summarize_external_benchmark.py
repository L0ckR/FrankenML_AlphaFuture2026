#!/usr/bin/env python3
"""Build a compact index from all eight completed, frozen benchmark results."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

ROOT = Path(__file__).resolve().parents[1]
CASES = ("ames", "bike", "adult", "covertype", "clothing_text", "wholesale", "annthyroid", "ranking")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "experiments/external_benchmark_20261021")
    args = parser.parse_args()
    base = args.root.resolve()
    rows, archive_hashes = [], set()
    for name in CASES:
        result_path = base / "results" / name / "result.json"
        reference_path = base / "references" / name / "result.json"
        result = json.loads(result_path.read_text())
        reference = json.loads(reference_path.read_text())
        protocol = json.loads((result_path.parent / "protocol.json").read_text())
        meta, report = result["metadata"], result["report"]
        metric = meta["metric"]
        agent_score = result["outer_metrics"].get(metric)
        reference_score = reference["outer_metrics"][metric]
        archive_hashes.add(result["archive_sha256"])
        rows.append({
            "case": name, "task_type": meta["task_type"], "metric": metric,
            "direction": "lower" if metric in ("rmse", "rmsle", "log_loss") else "higher",
            "agent_passed": result["passed"], "agent_metrics": result["outer_metrics"],
            "reference_metrics": reference["outer_metrics"], "train_prior_metrics": result["train_prior_metrics"],
            "agent_minus_reference": agent_score - reference_score if agent_score is not None else None,
            "relative_error_increase": agent_score / reference_score - 1
                if agent_score is not None and metric in ("rmse", "rmsle", "log_loss") else None,
            "agent_wall_seconds": result["wall_seconds"], "settings": protocol["settings"],
            "trials_successful": report.get("trials_successful", 0),
            "trials_attempted": report.get("trials_attempted", 0),
            "refits_successful": report.get("refits_successful", 0),
            "refits_attempted": report.get("refits_attempted", 0),
            "agent_internal_score": report.get("selection", {}).get("score"),
            "agent_inner_split": report.get("split", {}).get("kind"), "outer_split": meta["split"],
            "source_hashes_match_archive": result["checks"]["source_hashes_match_archive"],
            "result": str(result_path.relative_to(base)), "result_sha256": sha(result_path),
            "reference": str(reference_path.relative_to(base)), "reference_sha256": sha(reference_path),
            "reference_method": reference.get("method", reference.get("recipe")),
        })
    if len(archive_hashes) != 1 or not all(r["source_hashes_match_archive"] for r in rows):
        raise ValueError("Results do not share one unchanged archive")
    summary = {
        "benchmark": "external_benchmark_20261021", "release": "v11", "archive_sha256": archive_hashes.pop(),
        "cases_completed": len(rows), "cases_passed": sum(r["agent_passed"] for r in rows),
        "trials_successful": sum(r["trials_successful"] for r in rows),
        "trials_attempted": sum(r["trials_attempted"] for r in rows),
        "refits_successful": sum(r["refits_successful"] for r in rows),
        "refits_attempted": sum(r["refits_attempted"] for r in rows),
        "llm_enabled": False, "platform_score": None, "cases": rows,
        "limitations": [
            "One frozen split and one agent seed per case; no uncertainty or significance estimate",
            "Strong fixed local references, not reproduced SOTA or comparable Kaggle leaderboard results",
            "Budgets and number of fits differ between agent and references; timings are descriptive",
            "Public datasets and adapted protocols; no claim of unknown-distribution performance",
            "The official LightGBM ranking example has no verified underlying real-world corpus provenance",
            "LLM hypothesis generation is not exercised; FRANKEN_LLM=0",
            "These evaluated holdouts are now development evidence; future improvements need untouched tests",
        ],
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
            "packages": {p: importlib.metadata.version(p) for p in
                ("numpy", "pandas", "scipy", "scikit-learn", "catboost", "lightgbm", "xgboost")}},
    }
    destination = base / "summary.json"
    destination.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("cases_completed", "cases_passed", "trials_successful", "trials_attempted", "refits_successful")}, indent=2))


if __name__ == "__main__":
    main()
