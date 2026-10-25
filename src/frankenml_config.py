"""Run-local resource settings; no task-specific constants or learned weights."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def env_int(name: str, default: int, low: int, high: int) -> int:
    try:
        value = int(os.environ.get(name, default))
    except (ValueError, TypeError):
        value = default
    return max(low, min(high, value))


def available_memory_limit_mb(requested: int) -> int:
    """Respect a smaller development container without assuming the host's RAM."""
    limits = [requested]
    for name in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            text = Path(name).read_text().strip()
            if text != "max":
                actual = int(text) / (1024 ** 2)
                if 256 < actual < 2 ** 30:
                    # Keep at most 1 GiB for the hosting runtime in a bounded
                    # container, rather than silently reserving 18% of RAM.
                    limits.append(max(512, int(actual - min(1024, actual * .05))))
        except (OSError, ValueError):
            pass
    return min(limits)


@dataclass(frozen=True)
class Config:
    seconds: int = 10620
    threads: int = 8
    memory_mb: int = 32768
    seed: int = 2026
    policy: str = "portfolio"
    budget_mode: str = "time"
    max_trials: int | None = None
    primary_limit_source: str = ""
    ensemble: bool = True
    llm: bool = True
    llm_loop: str = "adaptive"
    llm_execution: str = "async"
    screening: bool = True
    llm_features: bool = True
    llm_api_format: str = "chat_completions"
    refit: bool = True
    trial_seconds: int = 720
    max_models: int = 3
    max_secondary_fits: int | None = None
    secondary_limit_source: str = ""

    def __post_init__(self):
        if self.budget_mode not in {"time", "count"}:
            raise ValueError("FRANKEN_BUDGET_MODE must be time or count")
        for field, source, time_default, count_default in (
            ("max_trials", "primary_limit_source", 10000, 72),
            ("max_secondary_fits", "secondary_limit_source", 40000, 8),
        ):
            value = getattr(self, field)
            if value is None:
                object.__setattr__(self, field, time_default if self.budget_mode == "time" else count_default)
            if not getattr(self, source):
                object.__setattr__(self, source, "explicit" if value is not None else
                                   "emergency" if self.budget_mode == "time" else "legacy")

    @classmethod
    def from_env(cls) -> "Config":
        budget_mode = os.environ.get("FRANKEN_BUDGET_MODE", "time")
        if budget_mode not in {"time", "count"}:
            raise ValueError("FRANKEN_BUDGET_MODE must be time or count")
        limits = {}
        for name, field, source, upper in (
            ("FRANKEN_MAX_TRIALS", "max_trials", "primary_limit_source", 10000),
            ("FRANKEN_MAX_SECONDARY_FITS", "max_secondary_fits", "secondary_limit_source", 40000),
        ):
            raw = os.environ.get(name)
            try:
                value = int(raw) if raw is not None else None
                if value is not None and value < 0:
                    raise ValueError("negative limit")
            except (ValueError, TypeError):
                value = None
            if value is not None:
                limits[field] = min(upper, value)
                limits[source] = "explicit"
        policy = os.environ.get("FRANKEN_POLICY", "portfolio")
        if policy not in {"portfolio", "greedy", "graph", "optuna"}:
            raise ValueError("FRANKEN_POLICY must be portfolio, greedy, graph or optuna")
        loop = os.environ.get("FRANKEN_LLM_LOOP", "adaptive")
        execution = os.environ.get("FRANKEN_LLM_EXECUTION", "async" if loop == "adaptive" else "sync")
        if execution not in {"sync", "async"}:
            raise ValueError("FRANKEN_LLM_EXECUTION must be sync or async")
        if execution == "async" and loop != "adaptive":
            raise ValueError("Asynchronous execution requires the adaptive LLM loop")
        api_format = os.environ.get("FRANKEN_LLM_API_FORMAT", "chat_completions")
        if loop not in {"legacy", "adaptive"}:
            raise ValueError("FRANKEN_LLM_LOOP must be legacy or adaptive")
        if api_format != "chat_completions":
            raise ValueError("The submission supports the organizer's baseline Chat Completions interface only")
        return cls(
            seconds=env_int("FRANKEN_SECONDS", 10620, 10, 10620),
            threads=env_int("FRANKEN_THREADS", 8, 1, 8),
            memory_mb=available_memory_limit_mb(env_int("FRANKEN_MEMORY_MB", 32768, 512, 32768)),
            seed=env_int("FRANKEN_SEED", 2026, 0, 2147483647),
            policy=policy,
            budget_mode=budget_mode,
            ensemble=os.environ.get("FRANKEN_ENSEMBLE", "1") != "0",
            llm=os.environ.get("FRANKEN_LLM", "1") != "0",
            llm_loop=loop,
            llm_execution=execution,
            screening=os.environ.get("FRANKEN_SCREENING", "1") != "0",
            llm_features=os.environ.get("FRANKEN_LLM_FEATURES", "1") != "0",
            llm_api_format=api_format,
            refit=os.environ.get("FRANKEN_REFIT", "1") != "0",
            trial_seconds=env_int("FRANKEN_TRIAL_SECONDS", 720, 5, 1800),
            max_models=env_int("FRANKEN_MAX_MODELS", 3, 1, 5),
            **limits,
        )

