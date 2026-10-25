"""Three new JSON-mode cells for previously timed-out internal contexts."""
import argparse
import asyncio
import datetime
import hashlib
import json
from pathlib import Path
from replay_live_cases import one


async def main(args):
    here = Path(__file__).resolve().parent
    out = here / "timeout_json_001"
    out.mkdir(exist_ok=False)
    cells = ["original_regression_call2", "original_regression_call8", "original_regression_call10"]
    start = {"cells": cells, "profile": "json_mode", "one_request_each": True,
             "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
             "max_total_request_seconds": 360, "sdk_retries": 0,
             "helper_sha256": hashlib.sha256((here / "replay_live_cases.py").read_bytes()).hexdigest(),
             "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             "scope": "Separate transport validation, not a resumed original attempt; no fits or external labels"}
    (out / "started.json").write_text(json.dumps(start, indent=2) + "\n")
    credentials = json.loads(Path(args.credentials).read_text())
    results = []
    for case in cells:
        result = await one(credentials, here / "cases" / (case + ".json"), "json_mode")
        results.append(result)
        (out / (case + "__json_mode.json")).write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({k: result.get(k) for k in ["case", "profile", "passed", "wall_seconds", "reasoning_tokens", "error_type", "validation"]}), flush=True)
    (out / "completed.json").write_text(json.dumps({"completed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "records": results,
            "full_production_admission_requires_separate_offline_replay": True,
            "causal_or_statistical_improvement_established": False}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--credentials", required=True)
    asyncio.run(main(parser.parse_args()))
