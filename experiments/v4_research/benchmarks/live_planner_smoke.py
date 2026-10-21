"""Probe the real planner with three prior inner experiments, never outer labels."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest():
    h = hashlib.sha256()
    for name in ("llm.py", "providers.py", "llm_vocabulary.py"):
        h.update(name.encode() + b"\0" + (ROOT / "frankenml" / name).read_bytes())
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--key-file", required=True, type=Path)
    parser.add_argument("--task", choices=("regression", "classification"), default="regression")
    args = parser.parse_args()
    before = digest()
    source = ROOT.with_name("alpha_automl") / "benchmarks" / "work" / args.task / "eval_portfolio"
    report = json.loads((source / "frankenml_report.json").read_text())
    old_run = Path(report["run_directory"])
    profile = json.loads((old_run / "profile.json").read_text())
    history = json.loads((old_run / "trials.json").read_text())[:3]
    parents = sorted((r for r in history if r.get("status") == "ok"),
                     key=lambda r: r["utility"], reverse=True)[:3]
    key = args.key_file.read_text().strip()
    os.environ.update(OPENAI_API_KEY=key, OPENAI_MODEL="qwen3.8-max",
                      OPENAI_BASE_URL="https://opencode.ai/inference/go/anthropic/v1",
                      FRANKEN_LLM_API_FORMAT="anthropic_messages", FRANKEN_LLM_USE_ENV_PROXY="1",
                      FRANKEN_LLM_LOOP="adaptive", FRANKEN_LLM_MAX_CALLS="3",
                      FRANKEN_LLM_MAX_TOKENS="6000", FRANKEN_LLM_FEATURES="1")
    from frankenml.llm import Planner
    work = ROOT / "validation" / "live_planner_smoke" / args.task
    work.mkdir(parents=True, exist_ok=False)
    planner = Planner({"description": (source / "task.md").read_text(),
                       "task_type": report["task_type"], "target": report["target"],
                       "metric": report["metric"], "validation": report["split"]},
                      work, time.monotonic() + 95, enabled=True)
    started = time.monotonic()
    proposals = planner.propose(profile, history, parents, remaining_seconds=90)
    result = {"task": args.task, "status": "ok" if proposals else "no_proposal",
              "wall_seconds": round(time.monotonic() - started, 3),
              "client_source_sha256_before": before, "client_source_sha256_after": digest(),
              "history_scope": "first three inner experiments from the prior development comparison",
              "prior_records": [r["trial_id"] for r in history],
              "outer_labels_read": False, "proposals": proposals, "llm_usage": planner.summary()}
    raw = json.dumps(result, ensure_ascii=False, indent=2).replace(key, "[REDACTED]")
    (work / "result.json").write_text(raw)
    print(raw, flush=True)
    return 0 if proposals else 1


if __name__ == "__main__":
    raise SystemExit(main())
