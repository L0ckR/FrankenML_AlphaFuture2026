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
                    limits.append(max(512, int(actual * .82)))
        except (OSError, ValueError):
            pass
    return min(limits)


@dataclass(frozen=True)
class Config:
    seconds: int = 10620
    threads: int = 8
    memory_mb: int = 26000
    seed: int = 2026
    policy: str = "portfolio"
    max_trials: int = 36
    ensemble: bool = True
    llm: bool = True
    refit: bool = True
    trial_seconds: int = 720
    max_models: int = 3

    @classmethod
    def from_env(cls) -> "Config":
        policy = os.environ.get("FRANKEN_POLICY", "portfolio")
        if policy not in {"portfolio", "greedy", "graph"}:
            raise ValueError("FRANKEN_POLICY must be portfolio, greedy or graph")
        return cls(
            seconds=env_int("FRANKEN_SECONDS", 10620, 10, 10620),
            threads=env_int("FRANKEN_THREADS", 8, 1, 8),
            memory_mb=available_memory_limit_mb(env_int("FRANKEN_MEMORY_MB", 26000, 512, 28000)),
            seed=env_int("FRANKEN_SEED", 2026, 0, 2147483647),
            policy=policy,
            max_trials=env_int("FRANKEN_MAX_TRIALS", 36, 1, 200),
            ensemble=os.environ.get("FRANKEN_ENSEMBLE", "1") != "0",
            llm=os.environ.get("FRANKEN_LLM", "1") != "0",
            refit=os.environ.get("FRANKEN_REFIT", "1") != "0",
            trial_seconds=env_int("FRANKEN_TRIAL_SECONDS", 720, 5, 1800),
            max_models=env_int("FRANKEN_MAX_MODELS", 3, 1, 5),
        )

