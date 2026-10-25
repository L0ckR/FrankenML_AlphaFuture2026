"""Separate request deadlines, failure recovery cadence and run failure budget.

RecoveryState owns bounded transport/role backoff; this policy never adds a
refilling credit cooldown after an ordinary failure. It accounts actual failed
HTTP wall time against a declared run allowance. Successful long responses do
not spend that allowance. Long runs retain two scheduled recovery tranches so
an early sustained outage cannot spend every later ordinary planning chance.
There are no background probes, sleeps or provider-disable latches here.

The owner still supplies an allowance after training/review/refit reservations.
Every schema correction shares the same absolute role deadline. The 120-second
ceiling preserves observed successful MiMo calls taking 100--116 seconds.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math


ROLE_SECONDS = {"planner": 150., "feature_hypothesis": 120., "feature_coder": 120.,
                "feature_code_repair": 120., "repair": 150., "review": 120.}
PAYLOAD_CHARACTERS = {"planner": 64000, "review": 48000,
                      "feature_hypothesis": 40000, "feature_coder": 40000,
                      "feature_code_repair": 40000, "repair": 48000}


def _finite(value, name):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(name + " must be finite")
    return value


@dataclass
class RequestPolicy:
    started_at: float
    global_deadline: float | None = None
    failed_wall_fraction: float = .15
    request_ceiling_seconds: float = 120.
    review_failure_reserve_seconds: float = 120.
    failed_wall_seconds: float = 0.
    cancelled_wall_seconds: float = 0.
    _ordinary_failed: float = field(default=0., init=False)
    _review_failed: float = field(default=0., init=False)
    _successful_wall: float = field(default=0., init=False)
    _calls: int = field(default=0, init=False)
    _successful_calls: int = field(default=0, init=False)
    _categories: dict = field(default_factory=dict, init=False)
    _last_elapsed: float = field(default=0., init=False)
    _maximum_elapsed: float = field(default=0., init=False)

    def __post_init__(self):
        self.started_at = _finite(self.started_at, "Policy start")
        # Compatibility for direct users without a run deadline. Planner always
        # supplies its actual absolute deadline; no runtime duration is inferred.
        if self.global_deadline is None:
            self.global_deadline = self.started_at + 3600.
        self.global_deadline = _finite(self.global_deadline, "Run deadline")
        self.request_ceiling_seconds = _finite(self.request_ceiling_seconds, "Request ceiling")
        self.failed_wall_fraction = _finite(self.failed_wall_fraction, "Failed wall fraction")
        self.review_failure_reserve_seconds = _finite(self.review_failure_reserve_seconds, "Review reserve")
        if self.request_ceiling_seconds <= 0 or not 0 < self.failed_wall_fraction <= 1 or self.review_failure_reserve_seconds < 0:
            raise ValueError("Invalid request policy allowance")
        self._duration = max(0., self.global_deadline - self.started_at)
        # At least one normal-length recovery request for short test/interactive
        # runs, always bounded by the actual run deadline and owner allowance.
        self._ordinary_budget = min(self._duration,
            max(self.request_ceiling_seconds, self.failed_wall_fraction * self._duration))
        self._review_budget = min(self._duration, self.review_failure_reserve_seconds)
        self._tranches = []
        if self._duration >= 3600. and self._ordinary_budget >= 6 * self.request_ceiling_seconds:
            self._tranches = [(self.started_at + fraction * self._duration, self.request_ceiling_seconds)
                              for fraction in (.5, .8)]
        self._initial_budget = self._ordinary_budget - sum(value for _, value in self._tranches)

    def _allowance(self, purpose, now):
        now = _finite(now, "Monotonic time")
        if purpose == "review":
            return max(0., self._review_budget - self._review_failed)
        unlocked = self._initial_budget + sum(value for when, value in self._tranches if now >= when)
        return max(0., unlocked - self._ordinary_failed)

    def _required_probe(self, now):
        return min(self.request_ceiling_seconds, max(0., self.global_deadline - now - 1.))

    def block_reason(self, purpose, now):
        now = _finite(now, "Monotonic time")
        required = self._required_probe(now)
        if required <= 0 or self._allowance(purpose, now) + 1e-8 >= required:
            return None
        if purpose == "review":
            return "review_failed_wall_budget_exhausted"
        if any(when > now for when, _ in self._tranches) and self._ordinary_budget - self._ordinary_failed + 1e-8 >= required:
            return "failed_wall_budget_deferred"
        return "failed_wall_budget_exhausted"

    def next_retry_seconds(self, purpose, now):
        now = _finite(now, "Monotonic time")
        reason = self.block_reason(purpose, now)
        if reason is None:
            return 0.
        if reason == "failed_wall_budget_deferred":
            for when, _ in self._tranches:
                if when > now and self._allowance(purpose, when) + 1e-8 >= self._required_probe(when):
                    return when - now
        # A finite run-budget state, not an infinite provider circuit breaker.
        # This also keeps JSON telemetry finite and lets the owner finish work.
        return max(0., self.global_deadline - now)

    def role_deadline(self, purpose, now, global_deadline, remaining_seconds=None):
        now = _finite(now, "Monotonic time")
        end = _finite(global_deadline, "Caller deadline")
        allowance = ROLE_SECONDS.get(purpose, 120.)
        if remaining_seconds is not None:
            requested = float(remaining_seconds)
            allowance = min(allowance, max(0., requested)) if math.isfinite(requested) else 0.
        return min(end - 1., self.global_deadline - 1., now + allowance)

    def request_seconds(self, purpose, now, role_deadline):
        now = _finite(now, "Monotonic time")
        remaining = max(0., min(_finite(role_deadline, "Role deadline"), self.global_deadline - 1.) - now)
        requested = min(remaining, self.request_ceiling_seconds)
        # Do not shorten a normal probe to a nearly exhausted failure balance.
        # A shorter existing role remainder may still be fully funded.
        return requested if self._allowance(purpose, now) + 1e-8 >= requested else 0.

    def record(self, purpose, now, elapsed, *, failed, cancelled=False, failure_kind=None):
        _finite(now, "Monotonic time")
        elapsed = _finite(elapsed, "Transport elapsed time")
        if elapsed < 0:
            raise ValueError("Transport elapsed time must be nonnegative")
        self._calls += 1
        self._last_elapsed = elapsed
        self._maximum_elapsed = max(self._maximum_elapsed, elapsed)
        if failed or cancelled:
            self.failed_wall_seconds += elapsed
            if purpose == "review":
                self._review_failed += elapsed
            else:
                self._ordinary_failed += elapsed
            if cancelled:
                self.cancelled_wall_seconds += elapsed
            kind = "cancelled" if cancelled else failure_kind if failure_kind in {
                "transient", "schema", "request", "internal", "permanent"} else "unspecified"
            item = self._categories.setdefault(kind, {"calls": 0, "wall_seconds": 0.})
            item["calls"] += 1
            item["wall_seconds"] += elapsed
        else:
            self._successful_calls += 1
            self._successful_wall += elapsed

    def summary(self, purpose, now):
        return {"policy": "run_failure_budget_v35", "request_ceiling_seconds": self.request_ceiling_seconds,
                "role_ceiling_seconds": ROLE_SECONDS.get(purpose, 120.),
                "run_duration_seconds": self._duration, "failed_wall_fraction": self.failed_wall_fraction,
                "failed_wall_seconds": round(self.failed_wall_seconds, 4),
                "cancelled_wall_seconds": round(self.cancelled_wall_seconds, 4),
                "ordinary_failed_wall_seconds": round(self._ordinary_failed, 4),
                "ordinary_failed_wall_budget_seconds": self._ordinary_budget,
                "ordinary_failed_wall_remaining_seconds": round(max(0., self._ordinary_budget-self._ordinary_failed), 4),
                "currently_available_failed_wall_seconds": round(self._allowance(purpose, now), 4),
                "review_failed_wall_seconds": round(self._review_failed, 4),
                "review_failed_wall_budget_seconds": self._review_budget,
                "recovery_tranches": [{"available_after_run_seconds": when-self.started_at,
                    "wall_seconds": value, "available": now >= when} for when, value in self._tranches],
                "block_reason": self.block_reason(purpose, now),
                "next_retry_seconds": round(self.next_retry_seconds(purpose, now), 4),
                "transport_cadence_owner": "RecoveryState; no failed-wall refill cooldown",
                "measured_calls": self._calls, "successful_calls": self._successful_calls,
                "successful_wall_seconds": round(self._successful_wall, 4),
                "last_elapsed_seconds": round(self._last_elapsed, 4),
                "maximum_elapsed_seconds": round(self._maximum_elapsed, 4),
                "failure_categories": {key: {"calls": value["calls"], "wall_seconds": round(value["wall_seconds"],4)}
                    for key,value in self._categories.items()},
                "review_wall_budget_independent": True,
                "caller_allowance_excludes_owner_reservations": True}
