"""Read-only progress, deliberately omitting metrics, predictions and targets."""
import argparse
import collections
import datetime
import json
from pathlib import Path


def read(path, default=None):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def lines(path):
    try:
        with path.open() as stream:
            for line in stream:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    pass  # Last append may be in progress.
    except FileNotFoundError:
        pass


def snapshot(root):
    plan = read(root / "comparison_plan.json", {})
    jobs = []
    for job in plan.get("schedule", []):
        directory = root / "runs" / job["arm"] / job["case"]
        receipt = read(directory / "harness_receipt.json")
        started = read(directory / "attempt_started.json")
        row = {"arm": job["arm"], "case": job["case"],
               "status": "complete" if receipt else "started" if started else "pending"}
        if receipt:
            row["technical_pass"] = receipt.get("passed")
            row["failed_checks"] = [k for k, v in receipt.get("checks", {}).items() if v is not True]
        if started:
            row["started_utc"] = started.get("started_utc")
        folders = sorted((directory / "task" / "frankenml_runs").glob("*"))
        if folders:
            work = folders[-1]
            events = list(lines(work / "events.jsonl"))
            llm = list(lines(work / "llm_events.jsonl"))
            row["engine_seconds"] = events[-1].get("elapsed_seconds") if events else None
            row["last_event"] = events[-1].get("event") if events else None
            counts = collections.Counter(event.get("event") for event in events)
            row["fit_events"] = {k: v for k, v in counts.items()
                                 if k in {"trial_complete", "trial_failed", "screen_fit_complete",
                                          "screen_fit_failed", "hypothesis_screened"}}
            row["llm_responses"] = dict(collections.Counter(
                event.get("status") for event in llm if event.get("event") == "response"))
            row["llm_http_failures"] = dict(collections.Counter(
                str(event.get("http_status")) for event in llm
                if event.get("event") == "response" and event.get("status") == "error"))
            screens = read(work / "screening_results.json", [])
            row["screening_reasons"] = dict(collections.Counter(r.get("reason") for r in screens))
            row["screening_physical_fits"] = sum(r.get("physical_fit_attempts", 0) for r in screens)
        jobs.append(row)
    return {"utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "protocol": str(root), "completed": sum(j["status"] == "complete" for j in jobs),
            "comparison_exists": (root / "comparison.json").is_file(), "jobs": jobs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    arguments = parser.parse_args()
    print(json.dumps(snapshot(arguments.root.resolve()), ensure_ascii=False, indent=2))
