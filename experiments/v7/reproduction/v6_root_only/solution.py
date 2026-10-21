"""Original autonomous ML agent. Platform interface: python solution.py task.md.

Uses the organizer's OPENAI_API_KEY / OPENAI_MODEL / OPENAI_BASE_URL unchanged.
Training processes never receive these variables. The top-level supervisor is
deliberately small and starts its wall-clock before numerical-library imports.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

START = time.monotonic()
START_WALL = time.time()


def main():
    from frankenml.config import Config
    conf = Config.from_env()
    try:
        allowed = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, set(allowed[:conf.threads]))
    except (AttributeError, OSError):
        pass
    task = Path(sys.argv[1] if len(sys.argv) > 1 else "task.md").resolve()
    if not task.is_file():
        raise FileNotFoundError(f"Task description does not exist: {task}")
    from frankenml.paths import resolve_output_path
    output_path = resolve_output_path(task)
    from frankenml.submission_state import new_run_id, run_directory, inspect_submission, training_summary
    run_id = new_run_id()
    evidence_directory = run_directory(task, run_id)
    directory = Path(__file__).resolve().parent
    env = os.environ.copy()
    env["PYTHONPATH"] = str(directory)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = str(conf.threads)
    from frankenml.sandbox import _process_tree, _proc_self_pid, _stop_processes
    supervisor_proc_pid = _proc_self_pid()
    proc = subprocess.Popen([sys.executable, "-u", "-m", "frankenml.engine", str(task), str(START), run_id],
                            env=env, cwd=directory, start_new_session=True)
    status = "completed"
    peak_mb = 0.
    cpu_observations = {}
    observed_pids = set()
    interrupted = None
    def request_stop(signum, frame):
        nonlocal interrupted
        interrupted = signum
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    try:
        ticks_per_second = os.sysconf("SC_CLK_TCK")
    except (AttributeError, OSError, ValueError):
        ticks_per_second = 100
    # Leave time for cooperative cleanup of separately-sessioned trial workers
    # and for the final runtime record before the external hard cutoff.
    shutdown_margin = min(2.0, max(0.3, conf.seconds * 0.01))
    try:
        while proc.poll() is None:
            memory_bytes, descendants = _process_tree(supervisor_proc_pid)
            observed_pids = descendants or observed_pids
            memory = memory_bytes / (1024 ** 2)
            peak_mb = max(peak_mb, memory)
            # /proc IDs are used only for reading. Managed environments may
            # expose different IDs to Popen and to /proc; the supervisor itself
            # is therefore the stable root of the aggregate memory measurement.
            for pid in descendants:
                try:
                    raw = Path(f"/proc/{pid}/stat").read_text()
                    fields = raw[raw.rfind(")") + 2:].split()
                    key = (pid, fields[19])  # PID plus process start time
                    cpu_observations[key] = max(cpu_observations.get(key, 0.0),
                                                (int(fields[11]) + int(fields[12])) / ticks_per_second)
                except (OSError, ValueError, IndexError):
                    pass
            if interrupted is not None:
                status = f"signal_{interrupted}"
                break
            if time.monotonic() - START >= conf.seconds - shutdown_margin:
                status = "deadline"
                break
            if memory > conf.memory_mb:
                status = "memory_limit"
                break
            time.sleep(min(.2, max(.01, START + conf.seconds - shutdown_margin - time.monotonic())))
    finally:
        if proc.poll() is None:
            # SIGTERM lets engine unwind its active _run_process and terminate
            # nested workers using their correct local Popen IDs. On ordinary
            # Linux, _stop_processes also signals all observed descendants.
            _stop_processes(proc, observed_pids - {supervisor_proc_pid},
                            grace_seconds=min(1.5, shutdown_margin * .75))
    if status == "completed" and proc.returncode != 0:
        status = "engine_error"
    provenance = inspect_submission(task, output_path, run_id, START_WALL)
    summary = training_summary(evidence_directory)
    # A current CSV is insufficient: v4 silently accepted an emergency prior
    # even after all models failed or the engine itself exited nonzero.
    exit_code = 0
    if status == "engine_error":
        code = proc.returncode or 1
        exit_code = code if code > 0 else 128 - code
        if provenance.get("reason") == "emergency_prior_only":
            status = "no_trained_submission"
    elif status == "deadline":
        if provenance["submission_ready"]:
            status = "deadline_with_trained_checkpoint"
        else:
            exit_code = 124
    elif status == "memory_limit":
        exit_code = 137
    elif status.startswith("signal_"):
        exit_code = 128 + int(status.split("_", 1)[1])
    elif not provenance["submission_ready"]:
        status = "no_trained_submission" if provenance.get("reason") == "emergency_prior_only" else "invalid_submission"
        exit_code = 70
    runtime = {"status": status, "returncode": proc.returncode, "exit_code": exit_code,
               "run_id": run_id, "output_path": str(output_path),
               "submission_provenance": provenance, "training": summary,
               "wall_seconds": round(time.monotonic() - START, 3),
               "budget_seconds": conf.seconds, "threads": conf.threads,
               "peak_process_tree_rss_mb": round(peak_mb, 2),
               "cpu_seconds_lower_bound": round(sum(cpu_observations.values()), 3),
               "memory_monitor_available": peak_mb > 0,
               "submission_exists": (output_path.is_file() and
                                     output_path.stat().st_mtime >= START_WALL),
               "submission_verified": provenance["submission_ready"],
               "memory_limit_mb": conf.memory_mb,
               "affinity_cpus": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None}
    from frankenml.journal import atomic_json
    atomic_json(task.parent / "frankenml_runtime.json", runtime)
    print(json.dumps(runtime), flush=True)
    if exit_code:
        print("FRANKEN_FAILURE=" + json.dumps({"status": status,
              "engine_returncode": proc.returncode, "exit_code": exit_code,
              "submission_reason": provenance["reason"], "training": summary}),
              file=sys.stderr, flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

