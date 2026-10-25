"""Best-effort native pool controls, separate from training exceptions.

Environment limits must be installed before numerical imports. Native library
discovery is an additional control: a broken controller must not discard a fit.
CPU affinity and the supervisor's resource limits remain independent of it.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
import sys

_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")
_ERRORS = (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError)
_events: list[dict] = []
_failure_count = 0


def configure_thread_environment(threads: int, environment=None) -> int:
    if isinstance(threads, bool) or not isinstance(threads, int) or not 1 <= threads <= 8:
        raise ValueError("threads must be an integer between 1 and 8")
    target = os.environ if environment is None else environment
    for name in _VARIABLES:
        target[name] = str(threads)
    return threads


def available_affinity():
    try:
        return sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError, ValueError):
        return None


def restrict_cpu_affinity(threads: int) -> dict:
    threads = configure_thread_environment(threads)
    allowed = available_affinity()
    result = {"requested_cpus": threads, "applied": False, "available_cpus": allowed}
    if allowed:
        try:
            os.sched_setaffinity(0, set(allowed[:threads]))
            result["applied"] = True
        except (AttributeError, OSError, ValueError) as exc:
            result["error_type"] = type(exc).__name__
    result["effective_cpus"] = available_affinity()
    return result


def _record_failure(stage: str, threads: int, exc: Exception) -> None:
    global _failure_count
    _failure_count += 1
    event = {"stage": stage, "requested_threads": threads,
             "error_type": type(exc).__name__,
             "fallback": "environment_and_estimator_limits",
             "effective_affinity": available_affinity()}
    if len(_events) < 16:
        _events.append(event)
        print("FRANKEN_THREAD_CONTROL=" + json.dumps(event), file=sys.stderr, flush=True)


def thread_control_diagnostics() -> dict:
    return {"native_control_failures": _failure_count,
            "events": [dict(event) for event in _events],
            "environment": {name: os.environ.get(name) for name in _VARIABLES},
            "effective_affinity": available_affinity()}


@contextmanager
def safe_threadpool_limits(limits: int):
    """Recover controller setup/restore failures, never a model's exception."""
    threads = configure_thread_environment(limits)
    controller = None
    entered = False
    try:
        from threadpoolctl import threadpool_limits
        controller = threadpool_limits(limits=threads)
        controller.__enter__()
        entered = True
    except _ERRORS as exc:
        _record_failure("initialization", threads, exc)
    # Keep yield outside the initialization handler: fit exceptions propagate.
    try:
        yield
    finally:
        if controller is not None:
            try:
                # threadpoolctl does not consume exceptions. Restore even when
                # __enter__ failed after constructing a partially active limit.
                controller.__exit__(None, None, None)
            except _ERRORS as exc:
                _record_failure("restoration" if entered else "initialization_cleanup", threads, exc)
