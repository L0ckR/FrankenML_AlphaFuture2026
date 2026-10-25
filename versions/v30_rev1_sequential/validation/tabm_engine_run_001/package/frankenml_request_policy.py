"""Wall-time admission for LLM requests, independent of call/token quotas.

The owner supplies its allowance *after* training, review and refit reserves.
All schema corrections share one absolute role deadline. A token bucket charges
failed/cancelled HTTP wall time (including invalid responses), not successful
work. It refills with elapsed monotonic time; recovery never latches off and
never sleeps the model-search owner. Review has its own bounded allowance.

Defaults are operational bounds, not measured provider latency guarantees.
The 120s cold request ceiling covers the observed V29 successful 113.5s call.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math


ROLE_SECONDS = {"planner": 150., "feature_hypothesis": 120., "feature_coder": 120.,
                "feature_code_repair": 120., "repair": 150., "review": 120.}
PAYLOAD_CHARACTERS = {"planner": 64000, "review": 48000,
                      "feature_hypothesis": 40000, "feature_coder": 40000,
                      "feature_code_repair": 40000, "repair": 48000}


@dataclass
class RequestPolicy:
    started_at: float
    capacity_seconds: float = 180.
    refill_per_second: float = .10
    request_ceiling_seconds: float = 120.
    # Wait for a normal-length probe: shrinking it after failures can censor a
    # healthy provider whose ordinary response needs 60--113 seconds forever.
    minimum_probe_seconds: float = 120.
    failed_wall_seconds: float = 0.
    cancelled_wall_seconds: float = 0.
    _credit: float = field(init=False)
    _updated_at: float = field(init=False)

    def __post_init__(self):
        self._credit = self.capacity_seconds
        self._updated_at = self.started_at

    def _refill(self, now):
        self._credit = min(self.capacity_seconds, self._credit +
                           max(0., now - self._updated_at) * self.refill_per_second)
        self._updated_at = max(now, self._updated_at)
        return max(0., self._credit)

    def next_retry_seconds(self, purpose, now):
        self._refill(now)
        if purpose == "review":
            return 0.
        return max(0., self.minimum_probe_seconds - self._credit) / self.refill_per_second

    def role_deadline(self, purpose, now, global_deadline, remaining_seconds=None):
        allowance = ROLE_SECONDS.get(purpose, 120.)
        if remaining_seconds is not None:
            requested = float(remaining_seconds)
            allowance = min(allowance, max(0., requested)) if math.isfinite(requested) else 0.
        return min(global_deadline - 1., now + allowance)

    def request_seconds(self, purpose, now, role_deadline):
        remaining = max(0., role_deadline - now)
        credit = self._refill(now)
        if purpose != "review" and credit + 1e-8 < min(self.minimum_probe_seconds, remaining):
            return 0.
        return min(remaining, self.request_ceiling_seconds,
                   credit if purpose != "review" else self.request_ceiling_seconds)

    def record(self, purpose, now, elapsed, *, failed, cancelled=False):
        self._refill(now)
        elapsed = max(0., float(elapsed))
        if not math.isfinite(elapsed):
            raise ValueError("Transport elapsed time must be finite")
        if failed or cancelled:
            self.failed_wall_seconds += elapsed
            if cancelled:
                self.cancelled_wall_seconds += elapsed
            if purpose != "review":
                # Negative debt retains scheduler/cancellation overrun; it is
                # never silently forgiven by clamping the stored balance.
                self._credit -= elapsed

    def summary(self, purpose, now):
        credit = self._refill(now)
        return {"policy": "wall_budget_v30", "request_ceiling_seconds": self.request_ceiling_seconds,
                "role_ceiling_seconds": ROLE_SECONDS.get(purpose, 120.),
                "failed_wall_seconds": round(self.failed_wall_seconds, 4),
                "cancelled_wall_seconds": round(self.cancelled_wall_seconds, 4),
                "failed_wall_credit_seconds": round(credit, 4),
                "failed_wall_capacity_seconds": self.capacity_seconds,
                "failed_wall_refill_per_second": self.refill_per_second,
                "next_retry_seconds": round(self.next_retry_seconds(purpose, now), 4),
                "review_wall_budget_independent": True,
                "caller_allowance_excludes_owner_reservations": True}
