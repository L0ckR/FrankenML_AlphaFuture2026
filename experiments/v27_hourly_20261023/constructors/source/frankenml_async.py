"""Owner-thread search coordinator; only HTTP and model processes overlap.

This module schedules development work. Final eligibility, sealed confirmation,
refitting and publication remain exclusively in Engine's existing evaluator.
"""
from __future__ import annotations

import copy
import json
import math
import time

from frankenml_harness import (CycleCost, LiveBudget, HarnessJournal,
    RecipeRegistry, freeze_observation, reserve_cycle, revalidate_reply, revalidate_action,
    builtin_allowance)
from frankenml_journal import atomic_json, fingerprint
from frankenml_search import sanitize
from frankenml_skills import experiment_ledger


class AsyncSearch:
    def __init__(self, engine):
        self.e = engine
        self.p = engine.planner
        self.lifecycle = HarnessJournal(engine.journal.emit)
        self.registry = RecipeRegistry()
        self.lease = None
        self.continuation = None
        self.observation = None
        self.ready = None
        self.flight = None
        self.completion = None
        self.serial = 0
        self.closed = False
        self.last_evidence = -1
        self.allow_overlap = getattr(engine.config, "llm_execution", "async") != "sync"
        self.stop_reason = None
        self.stop_details = {}
        self.last_cycle_failure = None
        self.residual_builtin_mode = False
        self.residual_builtin_entries = 0
        self.residual_builtin_attempts = 0
        self._manual_actions = set()
        self.receipts = []
        self.rejections = {}
        self.worker = None
        self.last_worker_event = 0.
        self.completed_feedback = 0
        self.failed_feedback = 0
        self._reply_request = None
        self._proposal_candidate = None

    def _context(self):
        e = self.e
        return dict(task_type=e.task.task_type, metric=e.task.metric,
                    task_metadata=e.task.task_metadata)

    def _snapshot(self, candidate=None):
        e = self.e
        parents = e.graph.ranked()[:3]
        if candidate and candidate.get("parent_id") not in {r["trial_id"] for r in parents}:
            parent = next((r for r in e.records if r["trial_id"] == candidate.get("parent_id")), None)
            if parent is not None:
                parents = [parent, *parents[:2]]
        return freeze_observation(e.task.profile, e.records, parents,
            e.research_results, split_hash=e.split_hash, **self._context())

    def _phase(self, name):
        return next((p for p in self.lease.cost.phases
                     if p.name == name and name in self.lease.remaining_phases), None) if self.lease else None

    def _held(self):
        held = {
            "primary_fits": 0, "secondary_fits": 0, "api_calls": 0,
            "output_tokens": 0, "wall_seconds": 0.}
        for lease in (self.lease, self.continuation):
            if lease and not lease.closed:
                for key, value in lease.held().items():
                    held[key] += value
        return held

    def _cycle_cost(self, *, request_done=False, candidate=None):
        e = self.e
        output = max(128, self.p._review_token_reserve())
        api_time = min(180., max(60., e.config.seconds * .1))
        fit_time = min(e.config.trial_seconds, max(15., 2 * e._followup_fit_reserve()))
        secondary_time = fit_time
        timing = getattr(e, "_cycle_timing", None)
        if (getattr(e.config, "budget_mode", "count") == "time"
                or (candidate or {}).get("family") == "llm_ensemble") and callable(timing):
            measured = timing(candidate)
            values = [measured[key] for key in ("api_seconds", "primary_seconds", "secondary_fit_seconds")]
            if any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not math.isfinite(value) or value <= 0 for value in values):
                raise ValueError("Cycle timing estimates must be finite positive seconds")
            api_time, fit_time, secondary_time = map(float, values)
        cost = CycleCost.for_task(e.task.task_type, request_tokens=output,
            request_seconds=api_time, fit_seconds=fit_time,
            secondary_fit_seconds=secondary_time,
            coder_tokens=output if e.config.llm_features else 0,
            coder_seconds=api_time if e.config.llm_features else 0,
            feedback_tokens=output, feedback_seconds=api_time)
        return CycleCost(tuple(p for p in cost.phases if p.name != "request")) if request_done else cost

    def _live_budget(self, candidate=None):
        e = self.e
        status = self.p.budget_status()
        refit = e.reserve()
        if candidate and candidate.get("family") == "llm_ensemble":
            refit = max(refit, e._ensemble_refit_reserve(candidate))
        return LiveBudget(max(0, e.config.max_trials - len(e.records)),
            max(0, e.max_secondary_fits - e.secondary_fits_attempted),
            status["calls_remaining"], status["output_tokens_remaining"], max(0., e.remaining()),
            finalization_seconds=refit + 8., final_review_seconds=e._review_wall_reserve(),
            final_review_calls=status["calls_reserved_for_review"],
            final_review_tokens=status["output_tokens_reserved_for_review"])

    def _reserve_continuation(self, cost, live):
        # Keep exactly one complete next cycle, including its own feedback.
        # Replenish after every promotion; never borrow from finalization or
        # credit hypothetical future overlap when reserving wall time.
        followup_cost = CycleCost(tuple(p for p in cost.phases if p.name != "request"))
        continuation, forecast = reserve_cycle(f"cycle_{self.serial}_next",
            followup_cost, live, active_leases=(self.lease,))
        self.continuation = continuation
        self.receipts.append({"cycle": self.serial, "continuation": True, **forecast})
        self.e.journal.emit("harness_continuation_reservation", cycle=self.serial, **forecast)

    def _reserve(self, *, request_done=False, candidate=None):
        e = self.e
        if self.closed or not e.graph.ranked() or not self.p.available:
            return False
        cost = self._cycle_cost(request_done=request_done, candidate=candidate)
        self.serial += 1
        live = self._live_budget(candidate)
        if request_done and self.continuation is not None:
            future, self.continuation = self.continuation, None
            # Fit/provider observations may have become slower since this hold
            # was made. The promoted cycle must afford the refreshed cost.
            promoted, receipt = reserve_cycle(future.lease_id, cost, live)
            self.receipts.append({"cycle": self.serial, "promotion": True, **receipt})
            e.journal.emit("harness_continuation_rechecked", lease_id=future.lease_id, **receipt)
            if promoted is None:
                self.last_cycle_failure = receipt
                e.journal.emit("harness_continuation_released", lease_id=future.lease_id,
                    reason="live_budget_changed_before_promotion",
                    receipts=[json.loads(v) for v in future.release("promotion_budget_changed").receipts_json])
                return False
            self.lease = promoted
            self.observation = self._snapshot(candidate)
            e.journal.emit("harness_continuation_promoted", lease_id=self.lease.lease_id)
        else:
            lease, receipt = reserve_cycle(f"cycle_{self.serial}", cost, live)
            self.receipts.append({"cycle": self.serial, **receipt})
            e.journal.emit("harness_cycle_reservation", cycle=self.serial, **receipt)
            if lease is None:
                self.last_cycle_failure = receipt
                return False
            self.lease = lease
            self.observation = self._snapshot(candidate)
        self.last_cycle_failure = None
        self._reserve_continuation(cost, live)
        return True

    def _stop(self, reason, **details):
        if self.stop_reason is None:
            self.stop_reason, self.stop_details = reason, details
            self.e.journal.emit("harness_search_stopped", reason=reason, **details)

    def _resize_ensemble_cycle(self, candidate):
        cost = self._cycle_cost(request_done=True, candidate=candidate)
        live = self._live_budget(candidate)
        lease, receipt = reserve_cycle(f"cycle_{self.serial}_ensemble", cost, live)
        self.receipts.append({"ensemble_resize": True, **receipt})
        self.e.journal.emit("harness_ensemble_cycle_repriced", **receipt)
        if lease is None:
            # Preserve the already held feedback call when a costly proposal
            # is declined, allowing the LLM to interpret the budget refusal.
            return False
        self._release("ensemble_cycle_repriced")
        self.lease = lease
        self.observation = self._snapshot(candidate)
        self._reserve_continuation(cost, live)
        return True

    def _idle_stop(self, allowance):
        e = self.e
        if len(e.records) >= e.config.max_trials:
            self._stop("primary_limit", limit=e.config.max_trials,
                limit_source=getattr(e.config, "primary_limit_source", "configured"))
        elif allowance <= 1 or "wall_seconds" in (self.last_cycle_failure or {}).get("insufficient", []):
            self._stop("wall_reserve", remaining_seconds=max(0., e.remaining()),
                finalization_seconds=e.reserve(), final_review_seconds=e._review_wall_reserve())
        elif self.last_cycle_failure and self.last_cycle_failure.get("reason") == "no_progress_research_action":
            self._stop("no_progress", action=self.last_cycle_failure["action"])
        elif {"api_calls", "output_tokens"} & set((self.last_cycle_failure or {}).get("insufficient", [])):
            self._stop("api_or_output_budget", api_limit_source=getattr(self.p, "api_limit_source", "configured"),
                output_limit_source=getattr(self.p, "output_limit_source", "configured"))
        elif not self.p.available:
            budget = self.p.budget_status()
            if (budget["calls_remaining"] <= budget["calls_reserved_for_review"]
                    or budget["output_tokens_remaining"] <= budget["output_tokens_reserved_for_review"]):
                self._stop("api_or_output_budget", api_limit_source=getattr(self.p, "api_limit_source", "configured"),
                    output_limit_source=getattr(self.p, "output_limit_source", "configured"))
            else:
                self._stop("provider_unavailable")
        elif "secondary_fits" in (self.last_cycle_failure or {}).get("insufficient", []):
            self._stop("secondary_limit", limit=e.max_secondary_fits,
                limit_source=getattr(e.config, "secondary_limit_source", "configured"))
        else:
            self._stop("no_candidates")

    def _skip(self, name, reason):
        if self._phase(name):
            self.lease = self.lease.skip(name, reason)

    def _release(self, reason, *, preserve_continuation=False):
        if self.lease:
            if not self.lease.closed:
                self.lease = self.lease.release(reason)
            self.e.journal.emit("harness_cycle_closed", lease_id=self.lease.lease_id,
                reason=reason, receipts=[json.loads(v) for v in self.lease.receipts_json])
        if self.ready:
            self.registry.finish(self.ready["key"], attempted=False)
        self.lease = self.observation = self.ready = None
        if self.continuation and not preserve_continuation:
            self.continuation = self.continuation.release(reason)
            self.e.journal.emit("harness_continuation_released",
                lease_id=self.continuation.lease_id, reason=reason,
                receipts=[json.loads(v) for v in self.continuation.receipts_json])
            self.continuation = None

    def _planning_context(self):
        e = self.e
        return {"remaining_wall_seconds": round(e.remaining(), 2),
            "refit_reserve_seconds": round(e.reserve(), 2),
            "review_reserve_seconds": round(e._review_wall_reserve(), 2),
            "trial_slots_remaining": max(0, e.config.max_trials-len(e.records)),
            "max_new_candidates": 1, "pending_candidates": len(self.registry.pending),
            "research_results": e.research_results,
            "secondary_fit_slots_remaining": max(0, e.max_secondary_fits-e.secondary_fits_attempted),
            "remaining_builtin_recipes": e.graph.remaining_builtin_recipes(),
            "hypothesis_screening": (e.screening.context() if getattr(e, "screening", None) else {"enabled": False}),
            "execution_contract": "Immutable development snapshot. Another model may finish while you reason. The coordinator revalidates your proposal; only the trusted evaluator selects or publishes.",
            "process_observation": self.worker or {"status": "idle"}}

    def _dispatch(self, method, phase, candidate=None):
        e = self.e
        item = self._phase(phase)
        if not item or self.flight or self.closed:
            return False
        held = self._held()
        allowance = min(item.wall_seconds, e.remaining() - e.reserve() - e._review_wall_reserve()
                        - (held["wall_seconds"]-item.wall_seconds) - 8.)
        if allowance < 2:
            return False
        self.observation = self._snapshot(candidate)
        self._saved_reserves = (self.p._extra_reserved_calls,
            getattr(self.p, "_extra_reserved_tokens", 0), getattr(self.p, "_cycle_feedback_reserved", False),
            getattr(self.p, "_cycle_coder_reserved", False))
        self.p._extra_reserved_calls += max(0, held["api_calls"]-item.api_calls)
        self.p._extra_reserved_tokens = self._saved_reserves[1] + max(0, held["output_tokens"]-item.output_tokens)
        future_phases = self.continuation.remaining_phases if self.continuation else ()
        self.p._cycle_feedback_reserved = (phase != "feedback" and self._phase("feedback") is not None
            or phase == "feedback" and "feedback" in future_phases)
        self.p._cycle_coder_reserved = (phase != "coder" and self._phase("coder") is not None
            or phase == "feedback" and "coder" in future_phases)
        identifier = f"llm_{self.lease.lease_id}_{phase}"
        before = self.p.budget_tokens
        before_unknown = getattr(self.p, "unknown_usage_calls", 0)
        before_calls = self.p.calls
        before_successful = self.p.successful_calls
        try:
            if method == "propose":
                started = self.p.begin_async(method, e.task.profile, e.records, e.graph.ranked()[:3],
                    allowance, context=self._planning_context())
                e._planning_rounds += 1
            elif method == "propose_code":
                started = self.p.begin_async(method, e.task.profile, e.graph.ranked()[0], remaining_seconds=allowance)
                e._coding_phase_attempted = True
                e._coding_phase_outcome = "proposal_requested_async"
            else:
                started = self.p.begin_async(method, candidate, e.task.profile, remaining_seconds=allowance)
            if not started:
                self._restore_reserves()
                return False
        except BaseException:
            self._restore_reserves()
            raise
        self.flight = {"id": identifier, "phase": phase, "method": method,
            "before_tokens": before, "observation": self.observation,
            "before_unknown_usage": before_unknown,
            "before_successful": before_successful,
            "interval_started": self.p.calls > before_calls,
            "candidate": copy.deepcopy(candidate)}
        if self.flight["interval_started"]:
            self.lifecycle.start("http", identifier, phase=phase, lease_id=self.lease.lease_id,
                                 observation_sha256=self.observation.sha256)
        self.last_evidence = len(e.records) + len(e.research_results)
        return True

    def _restore_reserves(self):
        calls, tokens, feedback, coder = self._saved_reserves
        self.p._extra_reserved_calls = calls
        self.p._extra_reserved_tokens = tokens
        self.p._cycle_feedback_reserved = feedback
        self.p._cycle_coder_reserved = coder

    def _poll(self):
        if not self.flight or self.completion is not None:
            return
        result = self.p.poll_async()
        if result is None:
            return
        self._restore_reserves()
        result["schema_valid_response"] = self.p.successful_calls > self.flight["before_successful"]
        terminal = "cancelled" if result["cancelled"] else "failed" if result.get("error") or not result["schema_valid_response"] else "ok"
        if self.flight["interval_started"]:
            self.lifecycle.finish("http", self.flight["id"], terminal)
        self.completion = (self.flight, result)
        self.flight = None

    def worker_tick(self, status):
        # Called by run_worker on its owner thread, never by its supervisor.
        # Do not expose stdout, incomplete scores, targets or task rows to LLM.
        self.worker = {key: status.get(key) for key in ("pid", "status", "elapsed_seconds", "peak_rss_mb")}
        self._poll()
        now = time.monotonic()
        if now-self.last_worker_event >= 5.:
            self.e.journal.emit("harness_worker_observed",
                process_elapsed_seconds=self.worker["elapsed_seconds"],
                **{k:v for k,v in self.worker.items() if k != "elapsed_seconds"})
            self.last_worker_event = now

    def _reject(self, reason, **details):
        self.rejections[reason] = self.rejections.get(reason, 0)+1
        self.e.journal.emit("harness_proposal_rejected", reason=reason, **details)
        feedback = getattr(self.p, "record_proposal_rejections", None)
        if callable(feedback):
            feedback([{"reason": reason, **details}],
                [self._proposal_candidate] if self._proposal_candidate else [],
                request=self._reply_request, stage="async_admission")

    def _admit(self, candidate, observation):
        e = self.e
        self._proposal_candidate = candidate
        try:
            candidate = sanitize(candidate)
            if candidate.get("family") == "llm_ensemble":
                e._validate_ensemble_candidate(candidate)
        except (TypeError, ValueError, OverflowError):
            self._reject("invalid_candidate")
            return False
        receipt = revalidate_reply(observation, candidate, e.records, e.research_results,
            profile=e.task.profile, split_hash=e.split_hash, **self._context(),
            seen=getattr(e.graph, "_semantic_seen", set()), pending=self.registry.pending)
        e.journal.emit("harness_proposal_revalidated", **receipt)
        if not receipt["accepted"]:
            self._reject(receipt["reason"])
            return False
        if candidate.get("feature_code_rejected"):
            self._reject("generated_code_rejected")
            return False
        if candidate.get("feature_request") and not candidate.get("feature_code"):
            if not e.config.llm_features or not self._phase("coder"):
                self._reject("coder_not_reserved")
                return False
            e._coding_phase_outcome = "hypothesis_accepted"
            return self._dispatch("code_features", "coder", candidate)
        self._skip("coder", "candidate_needs_no_coder")
        key = e.graph.semantic_fingerprint(candidate)
        if key in {e.graph.semantic_fingerprint(row) for row in e.graph.drafts}:
            self._reject("builtin_duplicate")
            return False
        candidate["origin"] = "llm"
        if candidate.get("feature_code"):
            e._coding_phase_outcome = "code_ready_for_training"
        registered = self.registry.reserve(key, observation.sha256, candidate.get("parent_id"))
        if not registered["accepted"]:
            self._reject(registered["reason"])
            return False
        self.ready = {"candidate": candidate, "key": key, "observation": observation}
        e._proposals_enqueued += 1
        return True

    def _feedback(self):
        # Close unusable model reservations before interpreting an error/tool.
        self._skip("coder", "cycle_reached_feedback")
        self._skip("primary", "no_primary_candidate_executed")
        self._skip("secondary", "no_secondary_candidate_executed")
        if not self._dispatch("propose", "feedback"):
            self.failed_feedback += 1
            self._release("feedback_unavailable")

    def _consume_reply(self):
        if self.completion is None:
            return
        flight, result = self.completion
        self.completion = None
        self._reply_request = copy.deepcopy(getattr(self.p, "_last_successful_request", None))
        self._proposal_candidate = None
        phase = flight["phase"]
        status = "cancelled" if result["cancelled"] else "failed" if result.get("error") or not result["schema_valid_response"] else "ok"
        self.lease = self.lease.consume(phase,
            actual_output_tokens=max(0, self.p.budget_tokens-flight["before_tokens"]), status=status,
            output_usage_known=getattr(self.p, "unknown_usage_calls", 0) == flight["before_unknown_usage"])
        if status != "ok":
            if phase == "feedback":
                self.failed_feedback += 1
            self._release("request_"+status)
            return
        value = result.get("result")
        actions = copy.deepcopy(getattr(self.p, "pending_research_actions", [])) if flight["method"] == "propose" else []
        if phase == "feedback":
            self.completed_feedback += 1
            self._release("feedback_completed", preserve_continuation=bool(value or actions))
            # The next candidate is a new cycle, with its own fit/check/feedback
            # reservation. It cannot spend the previous cycle's released hold.
            if not (value or actions):
                return
            next_candidate = (value[0] if isinstance(value, list) and value else value if isinstance(value, dict) else None)
            if not self._reserve(request_done=True, candidate=next_candidate):
                self._release("continuation_unavailable_after_feedback")
                return
        if actions:
            e = self.e
            receipt = revalidate_action(flight["observation"], actions[0], e.records,
                profile=e.task.profile, split_hash=e.split_hash, **self._context())
            e.journal.emit("harness_action_revalidated", **receipt)
            if actions[0].get("tool") in {"propose_blend", "propose_stack"}:
                compiled = e._compile_ensemble_action(actions[0]) if receipt["accepted"] else None
                if compiled is not None:
                    # The generic proposal lease cannot fund an arbitrarily
                    # expensive nested OOF fit. Reprice the entire cycle from
                    # the locked members, including checks/feedback/refitting.
                    if self._resize_ensemble_cycle(compiled):
                        if self._admit(compiled, flight["observation"]):
                            return
                        self._feedback()
                    else:
                        self._reject("ensemble_complete_cycle_unaffordable", stage="research_admission")
                        self._feedback()
                    return
                if not receipt["accepted"]:
                    self._reject(receipt["reason"], stage="research_admission")
                self._feedback()
                return
            self._skip("coder", "research_tool_selected")
            self._skip("primary", "research_tool_selected")
            if receipt["accepted"]:
                if not self._run_tool(actions[0]):
                    self._release("no_progress_research_action")
                    self.last_evidence = len(e.records) + len(e.research_results)
                    return
            else:
                self._reject(receipt["reason"], stage="research_admission")
            self._feedback()
            return
        candidate = (value[0] if isinstance(value, list) and value else value if isinstance(value, dict) else None)
        if candidate and self._admit(candidate, flight["observation"]):
            return
        if flight["method"] == "propose_code":
            self.e._coding_phase_outcome = "no_admitted_hypothesis"
        self._release("no_admitted_candidate")

    def _run_tool(self, action, *, automatic=False):
        e = self.e
        if not automatic:
            semantic_action = {k: v for k, v in action.items()
                if k not in {"reason", "evidence_claims", "evidence_audit"}}
            action_key = (len(e.records), e.secondary_fits_attempted, fingerprint(semantic_action))
            if action_key in self._manual_actions:
                self._reject("no_progress_research_action")
                self.last_cycle_failure = {"reason": "no_progress_research_action", "action": semantic_action["tool"]}
                return False
            self._manual_actions.add(action_key)
        secondary = self._phase("secondary")
        paired = action.get("tool") in {"ablate_feature_code", "validate_recipe_pair"}
        if paired and secondary is None:
            self._reject("secondary_not_reserved")
            return True
        if paired and action.get("folds", 2) > 2:
            self._reject("requested_folds_exceed_cycle_reservation")
            self._skip("secondary", "requested_folds_exceed_cycle_reservation")
            return True
        # Engine's tool evaluator uses this trusted, internal hold instead of
        # reserving this same secondary budget for a second time.
        feedback = self._phase("feedback")
        e._async_tool_budget = {
            "feedback_seconds": feedback.wall_seconds if feedback else 0.,
            "tool_seconds": secondary.wall_seconds if paired else 0.,
            "per_fit_seconds": secondary.wall_seconds/4 if paired else 0.,
            "continuation_seconds": self.continuation.held()["wall_seconds"] if self.continuation else 0.,
            "initiator": "automatic_cycle_check" if automatic else "llm"}
        before = e.secondary_fits_attempted
        try:
            e._research_action(action, automatic=automatic)
        finally:
            del e._async_tool_budget
        if secondary:
            if e.secondary_fits_attempted > before:
                self.lease = self.lease.consume("secondary", status="ok" if e.secondary_fits_attempted-before == 4 else "partial")
            else:
                self._skip("secondary", "secondary_cached_or_not_executed")
        return True

    def _run_candidate(self, candidate, allowance, *, proposed=False):
        e = self.e
        identifier = f"t{len(e.records):03d}_{fingerprint(candidate)[:8]}"
        self.lifecycle.start("model", identifier, trial_id=identifier,
                             semantic_fingerprint=e.graph.semantic_fingerprint(candidate))
        try:
            record, valid, test = e.run_trial(candidate, identifier, allowance)
        finally:
            self.worker = None
        self.lifecycle.finish("model", identifier, "ok" if record["status"] == "ok" else "failed")
        if proposed and self.ready and self.ready.get("screening_result_id"):
            e.screening.record_full_result(self.ready["screening_result_id"], record)
        e.records.append(record)
        e.graph.observe(record)
        if record["status"] == "ok":
            e.successes.append((record, valid, test))
            e.select()
        atomic_json(e.directory/"trials.json", e.records)
        atomic_json(e.directory/"experiment_ledger.json", experiment_ledger(e.records))
        if proposed:
            if candidate.get("feature_code"):
                e._coding_phase_outcome = ("trained_successfully"
                    if record.get("feature_applied") and record.get("training_completed")
                    and record["status"] == "ok" else "feature_execution_failed")
            self.registry.finish(self.ready["key"], attempted=True)
            self.ready = None
            self.lease = self.lease.consume("primary", status="ok" if record["status"] == "ok" else "failed")
            if record["status"] == "ok" and self._phase("secondary"):
                builtin = e._builtin_finalists()
                if candidate.get("feature_code"):
                    action = {"tool": "ablate_feature_code", "trial_id": identifier,
                              "reason": "Reserved exact generated-code comparison before LLM feedback"}
                elif builtin:
                    action = {"tool": "validate_recipe_pair", "trial_id": identifier,
                        "baseline_trial_id": e.successes[builtin[0]][0]["trial_id"],
                        "reason": "Reserved paired development check before LLM feedback"}
                else:
                    action = None
                if action:
                    self._run_tool(action, automatic=True)
            self._feedback()

    def _try_cycle(self):
        e = self.e
        evidence = len(e.records)+len(e.research_results)
        if (self.lease or self.closed or not e._baseline_ready()
                or evidence <= self.last_evidence or not self.p.available):
            return
        self.last_evidence = evidence
        if self._reserve():
            coding = e.config.llm_features and not e._coding_phase_attempted
            if not self._dispatch("propose_code" if coding else "propose", "request"):
                self._release("dispatch_unavailable")

    def run(self):
        e = self.e
        try:
            while not self.closed:
                self._poll()
                self._consume_reply()
                storage_available = getattr(e, "_search_storage_available", None)
                if callable(storage_available) and not storage_available():
                    self._stop("prediction_storage_reserve")
                    break
                self._try_cycle()
                if self.ready:
                    item = self.ready
                    receipt = revalidate_reply(item["observation"], item["candidate"], e.records,
                        e.research_results, profile=e.task.profile, split_hash=e.split_hash,
                        **self._context(), seen=getattr(e.graph, "_semantic_seen", set()))
                    if not receipt["accepted"]:
                        self._reject(receipt["reason"], stage="before_fit")
                        self._release("revalidation_failed")
                        continue
                    phase = self._phase("primary")
                    allowance = min(phase.wall_seconds, e.remaining()-e.reserve()-e._review_wall_reserve()
                        -(self._held()["wall_seconds"]-phase.wall_seconds)-8.)
                    if allowance <= 1 or len(e.records) >= e.config.max_trials:
                        self._release("primary_budget_exhausted")
                        continue
                    screening = getattr(e, "screening", None)
                    if item["candidate"].get("family") == "llm_ensemble" and not item.get("screened"):
                        item["screened"] = True
                        e.journal.emit("ensemble_subset_screening_skipped",
                            reason="locked_complete_ensemble_uses_full_training_and_nested_OOF")
                    if screening is not None and not item.get("screened"):
                        item["screened"] = True
                        protected = e.reserve()+e._review_wall_reserve()+self._held()["wall_seconds"]+8.
                        outcome = screening.evaluate(item["candidate"], protected_seconds=protected)
                        item["screening_result_id"] = outcome.get("trial_id")
                        if outcome.get("action") == "stop_screening":
                            # A reduced-data rejection is neither a full trial
                            # nor a permanent semantic ban. Feedback can revise
                            # it; a repeat gets an explicit full-fidelity path.
                            self.registry.finish(item["key"], attempted=False)
                            self.ready = None
                            self._feedback()
                            continue
                        # Screening spent only spare wall time. Recompute the
                        # full primary allowance before consuming its hold.
                        allowance = min(phase.wall_seconds, e.remaining()-e.reserve()-e._review_wall_reserve()
                            -(self._held()["wall_seconds"]-phase.wall_seconds)-8.)
                        if allowance <= 1:
                            self._release("primary_budget_exhausted_after_screening")
                            continue
                    e.graph.mark_seen(item["candidate"])
                    self._run_candidate(item["candidate"], allowance, proposed=True)
                    continue
                # Independent built-in work may use only unreserved resources.
                held = self._held()
                spare_slots = e.config.max_trials-len(e.records)-held["primary_fits"]
                final_reserve = (e.reserve()+e._review_wall_reserve()
                                 if self.lease else e._search_reserve())
                allowance = builtin_allowance(e.config.trial_seconds, e.remaining(), final_reserve,
                    active_cycle_seconds=held["wall_seconds"])
                residual = (getattr(e.config, "budget_mode", "count") == "time"
                    and not self.lease and not self.flight
                    and "wall_seconds" in (self.last_cycle_failure or {}).get("insufficient", []))
                if residual and not self.residual_builtin_mode:
                    self.residual_builtin_entries += 1
                    e.journal.emit("harness_residual_builtin_mode", reason="full_llm_cycle_does_not_fit",
                        remaining_seconds=max(0., e.remaining()), final_reserve_seconds=final_reserve,
                        builtin_allowance_seconds=allowance, active_cycle_seconds=held["wall_seconds"],
                        new_llm_cycles_rechecked_after_evidence=True)
                self.residual_builtin_mode = residual
                candidate = (e.graph.next(1-e.remaining()/e.config.seconds, allowance)
                    if spare_slots > 0 and allowance > 1 and (self.allow_overlap or not self.flight) else None)
                if candidate is not None:
                    self.residual_builtin_attempts += int(residual)
                    self._run_candidate(candidate, allowance)
                    continue
                if self.flight:
                    # API transport has a bounded role deadline. While idle,
                    # poll promptly without busy waiting or inventing new work.
                    if e.remaining() <= e.reserve()+e._review_wall_reserve()+3.:
                        self._stop("wall_reserve", phase="waiting_for_http")
                        break
                    time.sleep(.05)
                    continue
                self._idle_stop(allowance)
                break
        except BaseException as exc:
            self._stop("coordinator_error", error_type=type(exc).__name__)
            raise
        finally:
            if self.stop_reason is None:
                self._stop("externally_closed")
            self.closed = True
            if self.flight:
                self.p.cancel_async("search_closed")
                deadline = time.monotonic()+min(3., max(0., e.remaining()-e.reserve()))
                while self.flight and time.monotonic() < deadline:
                    self._poll()
                    if self.flight:
                        time.sleep(.02)
                if self.flight:
                    self._restore_reserves()
                    e.journal.emit("harness_transport_still_draining", final_review_skipped=True)
            if self.completion:
                flight, result = self.completion
                self.completion = None
                if self._phase(flight["phase"]):
                    self.lease = self.lease.consume(flight["phase"], status="cancelled",
                        actual_output_tokens=max(0, self.p.budget_tokens-flight["before_tokens"]),
                        output_usage_known=getattr(self.p, "unknown_usage_calls", 0) == flight["before_unknown_usage"])
            self._release("search_closed")
            atomic_json(e.directory/"harness.json", self.summary())

    def summary(self):
        return {"enabled": True, "execution": "async" if self.allow_overlap else "sync", "experimental": True,
            "budget_mode": getattr(self.e.config, "budget_mode", "count"),
            "stop_reason": self.stop_reason, "stop_details": self.stop_details,
            "concurrency": {"max_http": 1, "max_model_workers": 1, **self.lifecycle.summary()},
            "cycle_reservations": self.receipts, "proposal_rejections": self.rejections,
            "feedback_completed": self.completed_feedback, "feedback_failed": self.failed_feedback,
            "residual_builtin": {"entries": self.residual_builtin_entries,
                "physical_primary_attempts": self.residual_builtin_attempts,
                "final_reserve_preserved": True, "future_llm_admission_rechecked": True},
            "recipes": self.registry.metadata(), "search_closed": self.closed,
            "transport_drained": not self.p.async_pending,
            "selection_policy_changed": False, "quality_improvement_established": False}
