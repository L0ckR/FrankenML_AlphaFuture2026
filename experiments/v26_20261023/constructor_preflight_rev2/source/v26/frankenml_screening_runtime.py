"""Development-only multi-fidelity screening, outside trusted primary selection.

Only spare time is spent: the caller has already reserved full training,
matched checks, LLM feedback and finalization. Screening never observes outer
labels, marks a full recipe seen, updates TPE, or supplies ensemble predictions.
"""
from __future__ import annotations

import copy
import time

import numpy as np

from frankenml_evidence_memory import sha256
from frankenml_journal import atomic_json
from frankenml_screening import (make_screening_plan, paired_screening_evidence,
                                decide_screening_curve, screening_evidence_preflight)


class HypothesisScreening:
    def __init__(self, engine):
        self.e = engine
        self.enabled = bool(getattr(engine.config, "screening", False)
                            and engine.config.budget_mode == "time"
                            and engine.config.llm_loop == "adaptive")
        self.plan = None
        self.rungs = []
        self.results = []
        self.fits = []
        self.spent_seconds = 0.
        self.budget_seconds = engine.config.seconds * .12
        self.seen = set()
        self.cache = {}
        self.valid_units = None
        self.evidence_preflight = None
        self.cache_hits = 0

    def _plan(self):
        e = self.e
        if self.plan is None:
            self.rungs, self.plan = make_screening_plan(e.task.X, e.train_idx, e.valid_idx,
                e.split_info, task_type=e.task.task_type,
                y_train=e.task.y[e.train_idx] if e.task.y is not None else None,
                groups=e.task.groups, n_classes=len(e.task.classes), seed=e.config.seed)
            if self.plan.get("available"):
                # Retain global duplicate/group transitivity, including links
                # through rows outside the two current partitions.
                self.valid_units = self.rungs[0]["valid_units"].copy()
            atomic_json(e.directory / "screening_plan.json", self.plan)

    def _identity(self, recipe, rung, cap):
        e = self.e
        return {"recipe_sha256": sha256(e.graph.effective_config(recipe)),
            "train_indices_sha256": rung["train_indices_sha256"],
            "valid_indices_sha256": rung["valid_indices_sha256"],
            "seed": e.config.seed, "time_cap_seconds": cap, "metric": e.task.metric}

    def _fit(self, recipe, rung, cap, identifier, *, cache_baseline=False):
        e = self.e
        identity = self._identity(recipe, rung, cap)
        # The namespace, exact rows, role and actual resource cap are all part
        # of identity. No primary/secondary/TPE cache can alias this result.
        key = sha256({"purpose": "hypothesis_screening", "identity": identity,
                      "threads": e.config.threads, "memory_mb": e.config.memory_mb,
                      "plan_sha256": rung["plan_sha256"]})
        if cache_baseline and key in self.cache:
            self.cache_hits += 1
            record, prediction = self.cache[key]
            return record, prediction, True, identity
        coordinator = getattr(e, "async_search", None)
        if coordinator is not None:
            coordinator.lifecycle.start("model", identifier, phase="hypothesis_screening")
        record = None
        try:
            record, prediction, _ = e.run_trial(copy.deepcopy(recipe), identifier, cap,
                evaluation={**rung, "purpose": "hypothesis_screening"})
        finally:
            if coordinator is not None:
                coordinator.worker = None
                coordinator.lifecycle.finish("model", identifier,
                    "ok" if record is not None and record.get("status") == "ok" else "failed")
        self.fits.append(record)
        atomic_json(e.directory / "screen_trials.json", self.fits)
        if cache_baseline and record.get("status") == "ok" and prediction is not None:
            # Prediction cache is independently bounded; never cache trained
            # preprocessors across different sample sizes or row identities.
            size = prediction.nbytes
            while self.cache and (len(self.cache) >= 16 or size + sum(
                    p.nbytes for _, p in self.cache.values()) > 16 * 1024 ** 2):
                self.cache.pop(next(iter(self.cache)))
            if size <= 16 * 1024 ** 2:
                self.cache[key] = (record, prediction)
        return record, prediction, False, identity

    def evaluate(self, candidate, *, protected_seconds):
        if not self.enabled:
            return {"action": "promote_full", "reason": "screening_disabled"}
        started = time.monotonic()
        before_fits = len(self.fits)
        result = {"trial_id": f"screen_{len(self.results):04d}",
            "tool": "screen_hypothesis", "status": "unavailable",
            "candidate_sha256": sha256(self.e.graph.effective_config(candidate)),
            "candidate_family": candidate.get("family"), "baseline_trial_id": candidate.get("parent_id"),
            "scope": "adaptive primary-validation screening; no secondary or sealed confirmation",
            "publication_authorized": False, "full_promotion_required": True,
            "action": "promote_full", "observations": []}
        try:
            self._evaluate(candidate, result, started, protected_seconds)
        except (ValueError, TypeError, KeyError, ArithmeticError) as exc:
            # Screening is optional. A diagnostic failure is never evidence
            # that the full recipe is bad, and cannot replace the anchor.
            result.update(status="error", action="promote_full",
                          reason="screening_unavailable", error=f"{type(exc).__name__}: {exc}"[:500])
        finally:
            elapsed = time.monotonic() - started
            self.spent_seconds += elapsed
            result.update(elapsed_seconds=elapsed, physical_fit_attempts=len(self.fits)-before_fits,
                full_data_quality_measured=False, secondary_confirmed=False)
            self.results.append(result)
            atomic_json(self.e.directory / "screening_results.json", self.results)
            if result["observations"] or result["physical_fit_attempts"]:
                visible = {"trial_id": result["trial_id"], "tool": "screen_hypothesis",
                    "status": result["status"], "scope": result["scope"], "reason": result.get("reason"),
                    "baseline_trial_id": result.get("baseline_trial_id"),
                    "new_training_performed": any(r.get("training_completed") for r in self.fits[before_fits:]),
                    "screening": self._compact(result)}
                self.e.research_results.append(visible)
                atomic_json(self.e.directory / "research_results.json", self.e.research_results)
            self.e.journal.emit("hypothesis_screened", result=self._compact(result))
        return result

    def _evaluate(self, candidate, result, started, protected):
        e = self.e
        self._plan()
        if not self.plan.get("available"):
            result["reason"] = self.plan.get("reason", "no_valid_subsets")
            return
        key = result["candidate_sha256"]
        if key in self.seen:
            result["reason"] = "previously_screened_full_fidelity_second_chance"
            return
        parent = next((r for r in e.records if r.get("trial_id") == candidate.get("parent_id")
                       and r.get("status") == "ok"), None)
        if parent is None:
            result["reason"] = "no_measured_parent"
            return
        result["baseline_trial_id"] = parent["trial_id"]
        # Fixed validation semantics and metric-work limits are known before
        # any subprocess starts. An impossible diagnostic cannot justify four
        # fitted models; preserve the ordinary full-row path instead.
        if self.evidence_preflight is None:
            self.evidence_preflight = screening_evidence_preflight(e.y_valid,
                task_type=e.task.task_type, metric=e.task.metric,
                n_classes=len(e.task.classes), valid_units=self.valid_units)
        result["evidence_preflight"] = copy.deepcopy(self.evidence_preflight)
        if not self.evidence_preflight["available"]:
            result["reason"] = "evidence_preflight_" + self.evidence_preflight["reason"]
            return
        family_costs = [r["elapsed_seconds"] for r in e.records if r.get("status") == "ok"
                        and r.get("candidate", {}).get("family") == candidate.get("family")]
        expected = max(float(parent.get("elapsed_seconds", 0)),
                       float(np.median(family_costs[-8:])) if family_costs else e.graph.expected_cost(candidate))
        # Four subprocesses plus vectorization can cost more than one already
        # cheap full fit. Do not force screening simply to count more trials.
        if expected < 8.:
            result["reason"] = "measured_full_fit_already_cheap"
            return
        if not family_costs or (len(self.seen)+1) % 4 == 0:
            result["reason"] = "protected_full_fidelity_exploration"
            self.seen.add(key)
            return
        budget = min(self.budget_seconds-self.spent_seconds,
                     e.remaining()-protected, 180., max(30., 1.5*expected))
        low = [r for r in self.rungs if not r["full_fidelity"]]
        if len(low) < 2 or budget < 24.:
            result["reason"] = "insufficient_spare_screening_budget"
            return
        result["budget_seconds"] = budget
        result["protected_full_cycle_seconds"] = protected
        deadline = started + budget
        cap = min(float(e.config.trial_seconds), 60., (budget-4.)/(2*len(low)))
        result["per_fit_seconds"] = cap
        result["cost_preflight"] = []
        measured_pair = None
        for index, rung in enumerate(low):
            # A scheduling estimate, never a claim about statistical fidelity
            # or a guaranteed runtime bound. After the first pair, actual
            # elapsed worker times replace the full-fit row-scaling estimate.
            estimate = (expected * rung["train_rows"] / len(e.train_idx) + 2.
                        if measured_pair is None else
                        1.25 * measured_pair["elapsed_seconds"] *
                        rung["train_rows"] / measured_pair["train_rows"] + 1.)
            result["cost_preflight"].append({"rung_id": rung["rung_id"],
                "estimated_fit_seconds": estimate, "fit_cap_seconds": cap,
                "basis": "full_fit_row_scaled_plus_startup" if measured_pair is None
                         else "observed_subset_pair_elapsed_row_scaled"})
            if estimate > cap:
                result.update(action="promote_full", reason="insufficient_measured_subset_fit_budget")
                return
            if min(deadline-time.monotonic(), e.remaining()-protected) < 2*cap+1.:
                result.update(action="promote_full", reason="screening_budget_exhausted_promote_uncertain")
                return
            paired = []
            pair_elapsed = []
            for role, recipe in (("baseline", parent["candidate"]), ("candidate", candidate)):
                if min(deadline-time.monotonic(), e.remaining()-protected) < cap+.5:
                    result.update(action="promote_full", reason="incomplete_pair_budget_promote_uncertain")
                    return
                identifier = f"{result['trial_id']}_{rung['rung_id']}_{role}"
                self.seen.add(key)
                fit_started = time.monotonic()
                rec, pred, cached, identity = self._fit(recipe, rung, cap, identifier,
                                                       cache_baseline=role == "baseline")
                paired.append((rec, pred, cached, identity))
                if not cached:
                    pair_elapsed.append(max(0., time.monotonic()-fit_started))
                # No usable paired metric can follow a failed arm. In
                # particular, do not pay for a challenger after a baseline
                # timeout; this is missing evidence, not negative evidence.
                if rec.get("status") != "ok" or pred is None:
                    result.update(action="promote_full", reason="incomplete_pair_promote_uncertain",
                                  failed_pair_role=role, failed_fit_status=rec.get("status"))
                    return
            baseline, challenger = paired
            if pair_elapsed:
                measured_pair = {"elapsed_seconds": max(pair_elapsed), "train_rows": rung["train_rows"]}
            evidence = paired_screening_evidence(e.y_valid, challenger[1], baseline[1],
                task_type=e.task.task_type, metric=e.task.metric, n_classes=len(e.task.classes),
                valid_units=self.valid_units, seed=e.config.seed,
                deadline=min(deadline, time.monotonic()+e.remaining()-protected))
            observation = {"plan_sha256": rung["plan_sha256"], "rung_id": rung["rung_id"],
                "train_rows": rung["train_rows"], "full_fidelity": False,
                "baseline_identity": baseline[3], "candidate_identity": challenger[3],
                "baseline_fit_id": baseline[0]["trial_id"], "candidate_fit_id": challenger[0]["trial_id"],
                "baseline_cached": baseline[2], "evidence": evidence}
            result["observations"].append(observation)
            decision = decide_screening_curve(result["observations"], last_low_rung=index == len(low)-1)
            result.update(status="ok", action=decision["action"], reason=decision["reason"])
            if decision["action"] != "continue":
                return
        result["action"] = "promote_full"

    @staticmethod
    def _compact(result):
        return {"candidate_sha256": result["candidate_sha256"],
            "candidate_family": result["candidate_family"], "baseline_trial_id": result.get("baseline_trial_id"),
            "decision": result["action"], "reason": result.get("reason"),
            "physical_fit_attempts": result.get("physical_fit_attempts", 0),
            "elapsed_seconds": result.get("elapsed_seconds", 0.),
            "full_promotion_required": True, "publication_authorized": False,
            "rungs": [{"train_rows": r["train_rows"], **r["evidence"]} for r in result["observations"]]}

    def context(self):
        return {"enabled": self.enabled, "spent_seconds": round(self.spent_seconds, 2),
            "budget_seconds": self.budget_seconds,
            "contract": "Matched parent/candidate learning curves can screen costly hypotheses. Reduced-data scores never authorize publication or prove full-data harm; uncertain or improving curves and repeated proposals receive full training.",
            "recent": [self._compact(r) for r in self.results[-2:]]}

    def record_full_result(self, identifier, record):
        result = next((r for r in self.results if r["trial_id"] == identifier), None)
        if result is None or result["action"] != "promote_full":
            raise ValueError("Full promotion must refer to a recorded screening decision")
        result.update(full_trial_id=record["trial_id"], full_training_status=record["status"],
            full_training_completed=bool(record.get("training_completed")),
            full_training_rows=record.get("actual_training_rows"))
        atomic_json(self.e.directory / "screening_results.json", self.results)

    def summary(self):
        return {"enabled": self.enabled, "plan": self.plan, "budget_seconds": self.budget_seconds,
            "spent_seconds": self.spent_seconds, "hypotheses_considered": len(self.results),
            "hypotheses_screened": sum(bool(r["observations"]) for r in self.results),
            "physical_fit_attempts": len(self.fits),
            "baseline_cache_hits": self.cache_hits,
            "evidence_preflight": self.evidence_preflight,
            "preflight_skips": sum(r.get("reason", "").startswith("evidence_preflight_")
                                   or r.get("reason") == "insufficient_measured_subset_fit_budget"
                                   for r in self.results),
            "successful_fits": sum(r.get("status") == "ok" for r in self.fits),
            "screened_out": sum(r["action"] == "stop_screening" for r in self.results),
            "full_training_requested": sum(r["action"] == "promote_full" for r in self.results),
            "subset_predictions_enter_ensemble": False, "quality_improvement_established": False,
            "results_file": "screening_results.json", "fits_file": "screen_trials.json"}
