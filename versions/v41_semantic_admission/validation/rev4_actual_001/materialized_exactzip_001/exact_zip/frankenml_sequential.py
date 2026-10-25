"""Sequential propose -> measure -> inspect -> validate search, under one deadline.

There are no worker callbacks, background planner jobs or overlapping cycles.
Models, LLM requests and research tools finish before the next operation starts.
Publication, final review and full refit remain the trusted Engine's responsibility.
"""
from __future__ import annotations

import time

from frankenml_journal import atomic_json, fingerprint
from frankenml_search import sanitize
from frankenml_skills import experiment_ledger


class SequentialSearch:
    def __init__(self, engine):
        self.e = engine
        self.stop_reason = None
        self.started = time.monotonic()
        self.phase_seconds = {}
        self.phase_counts = {}
        # Shared live accounting lets admission checks protect exploration and
        # reasoning time using work actually spent, not an ever-growing queue.
        self.e._search_phase_accounting = {"seconds": self.phase_seconds, "counts": self.phase_counts}
        self.expansion_continuations = 0
        self.midsearch_checks = 0
        self._last_check_time = self.started
        self._last_check_evidence = None
        if hasattr(self.e.graph, "set_run_budget"):
            self.e.graph.set_run_budget(self.e.config.seconds)

    def _perform(self, phase, operation, *args, **kwargs):
        started = time.monotonic()
        try:
            return operation(*args, **kwargs)
        finally:
            self.phase_seconds[phase] = self.phase_seconds.get(phase, 0.) + time.monotonic() - started
            self.phase_counts[phase] = self.phase_counts.get(phase, 0) + 1

    def _next(self):
        e = self.e
        remaining = e.remaining()
        reserve = e._search_reserve()
        allowance = min(e.config.trial_seconds, max(0., remaining - reserve - 3.))
        if allowance <= 1.:
            return None
        # Bound metadata work too. A partially scanned graph has not exhausted
        # its recipes: the next iteration resumes the exact remaining parents.
        deadline = min(e.deadline - reserve - 3., time.monotonic() + 2.)
        return self._perform("candidate_search", e.graph.next,
            1. - remaining / e.config.seconds, allowance, deadline=deadline)

    def _can_retry(self):
        e = self.e
        receipt = getattr(e.planner, "planning_attempt_status", lambda: {})()
        return bool(e.planner.available and receipt.get("retry_allowed")
            and receipt.get("evidence_key") == f"{len(e.records)}:{len(e.research_results)}"
            and e._llm_allowance() >= 20.)

    def _generate_features(self, candidate):
        e = self.e
        if not (candidate.get("feature_request") and not candidate.get("feature_code")
                and e.config.llm_features and e.planner.available):
            return candidate
        allowance = e._llm_allowance(candidate, maximum=180.)
        if allowance >= 15.:
            try:
                candidate = self._perform("code_generation", e.planner.code_features,
                    candidate, e.task.profile, remaining_seconds=allowance)
            except Exception as exc:
                candidate = {**candidate, "feature_code_rejected": f"Coder failed: {type(exc).__name__}"}
        else:
            candidate = {**candidate, "feature_code_rejected": "Insufficient time for coder and model training"}
        if candidate.get("feature_code_rejected"):
            e.journal.emit("feature_generation_rejected", reason=candidate["feature_code_rejected"])
        try:
            candidate = sanitize(candidate)
        except (ValueError, TypeError, OverflowError) as exc:
            candidate = {**candidate, "feature_code_rejected": str(exc)}
            candidate.pop("feature_code", None)
        if candidate.get("feature_code") and e.graph.is_seen(candidate):
            rejection = {"reason": "generated_semantic_duplicate",
                "semantic_fingerprint": e.graph.semantic_fingerprint(candidate),
                "detail": "Generated code resolves to an already attempted effective configuration"}
            e.graph.last_enqueue_rejections.append(rejection)
            counts = e.graph.proposal_rejections_by_reason
            counts[rejection["reason"]] = counts.get(rejection["reason"], 0) + 1
            feedback = getattr(e.planner, "record_proposal_rejections", None)
            if callable(feedback):
                feedback([rejection], [candidate], request=None, stage="post_codegen")
            e.journal.emit("llm_proposals_rejected", reasons=[rejection])
            return None
        e.graph.mark_seen(candidate)
        return candidate

    def _screen(self, candidate):
        e = self.e
        if (candidate.get("origin") != "llm" or candidate.get("family") == "llm_ensemble"
                or not getattr(e.screening, "enabled", False)):
            return None
        # Optional low-fidelity work may use only spare time beyond the full
        # candidate, its eligibility checks, normal feedback and finalization.
        protected = e._search_reserve() + max(10., 1.3 * e.graph.expected_cost(candidate)) + 30.
        return self._perform("screening", e.screening.evaluate, candidate, protected_seconds=protected)

    def _check_candidates(self):
        e = self.e
        now = time.monotonic()
        evidence = (len(e.records), len(e.research_results))
        interval = max(5., min(60., e.config.seconds * .02))
        if (len(e.records) < 3 or now - self._last_check_time < interval
                or evidence == self._last_check_evidence):
            return
        self._last_check_time, self._last_check_evidence = now, evidence
        if self._perform("secondary_validation", e._automatic_recipe_checks, final=False):
            self.midsearch_checks += 1
            self._perform("selection", e.select)
            self._perform("planning", e._ask, idle=True)

    def _fit(self, candidate, screened):
        e = self.e
        # API/code/screening wall time has already elapsed; never reuse a stale
        # allowance calculated before those operations.
        allowance = min(e.config.trial_seconds, max(0., e.remaining() - e._search_reserve() - 3.))
        if allowance <= 1.:
            e.graph.discard(candidate, split_hash=e.split_hash, reason="search_budget_exhausted_before_fit")
            self.stop_reason = "finalization_reserve"
            return
        trial_id = f"t{len(e.records):03d}_{fingerprint(candidate)[:8]}"
        record, valid, test = self._perform("primary_fit", e.run_trial, candidate, trial_id, allowance)
        e.records.append(record)
        e.graph.observe(record)
        if screened and screened.get("trial_id"):
            e.screening.record_full_result(screened["trial_id"], record)
        if record["status"] == "ok":
            e.successes.append((record, valid, test))
            self._perform("selection", e.select)
        elif (candidate.get("feature_code") and e.config.llm_features and e.planner.available
                and len(e.records) < e.config.max_trials):
            try:
                repair_allowance = e._llm_allowance(candidate, maximum=60.)
                repaired = (self._perform("code_repair", e.planner.repair, candidate,
                    record.get("error", ""), e.task.profile, remaining_seconds=repair_allowance,
                    failure_record=record) if repair_allowance >= 20. and e.graph.pending_count < 2 else None)
                if repaired:
                    repaired.update(parent_id=trial_id, changed_component="repair")
                    e._proposals_enqueued += e.graph.enqueue([repaired])
            except Exception as exc:
                e.journal.emit("repair_degraded", **e._llm_failure_fields(exc, "repair"))
        atomic_json(e.directory / "trials.json", e.records)
        atomic_json(e.directory / "experiment_ledger.json", experiment_ledger(e.records))

    def run(self):
        e = self.e
        if hasattr(e.graph, "set_feature_profile"):
            from frankenml_features import feature_search_profile
            e.graph.set_feature_profile(feature_search_profile(e.task.X.iloc[e.train_idx]))
        e.journal.emit("sequential_search_started", architecture="sequential_v35",
            execution="sync", concurrent_planning=False, budget_mode=e.config.budget_mode)
        if e.config.llm_loop == "legacy":
            self._perform("planning", e._ask)
        while len(e.records) < e.config.max_trials:
            if hasattr(e, "_refresh_expansion_gate"):
                e._refresh_expansion_gate()
            if e.remaining() <= e._search_reserve() + 8.:
                # Reclaim a completed check's unused reservation before the
                # final lock. Sealed labels have not been read at this stage.
                blend = getattr(e, "_fit_automatic_blend", None)
                if callable(blend) and self._perform("automatic_whole_blend", blend):
                    self._perform("selection", e.select)
                    continue
                if self._perform("secondary_validation", e._automatic_recipe_checks, final=False):
                    self.midsearch_checks += 1
                    self._perform("selection", e.select)
                    continue
                self.stop_reason = "finalization_reserve"
                break
            if not e._search_storage_available():
                self.stop_reason = "prediction_storage_budget"
                break
            if e.config.max_trials - len(e.records) == 1:
                # The primary count is a real budget too. Give an already
                # actionable whole-recipe plan its one remaining slot before a
                # normal mutation consumes it. The helper checks the complete
                # primary/paired/refit wall allowance and never retries fits.
                blend = getattr(e, "_fit_automatic_blend", None)
                if callable(blend) and self._perform("automatic_whole_blend", blend):
                    self._perform("selection", e.select)
                    continue
            evidence_before = (len(e.records), len(e.research_results))
            candidate = None
            if e.config.llm_loop == "adaptive":
                # The first measured planning call chooses model, representation
                # or inspection. Generated features are still available through
                # an explicit feature_request; do not force a code proposal before
                # the LLM has inspected its first three baseline measurements.
                self._perform("planning", e._ask)
            else:
                candidate = self._perform("code_hypothesis", e._coding_candidate)
            if candidate is None:
                candidate = self._next()
            if candidate is None and getattr(e.graph, "has_pending_expansion", False):
                self.expansion_continuations += 1
                continue
            if candidate is None and e.config.llm_loop == "adaptive":
                self._perform("planning", e._ask, idle=True)
                candidate = self._next()
            if candidate is None:
                # A complete blend can reserve almost all search slack without
                # crossing the reserve+8 edge above. An empty ordinary queue
                # therefore does not establish exhaustion: dispatch the very
                # action whose reservation made ordinary candidates unaffordable.
                # The Engine owns its one-attempt guard and returns True after
                # terminal failure too. Re-entering the loop releases unused
                # reservations and permits new work; this never retries the blend
                # or consumes final confirmation.
                blend = getattr(e, "_fit_automatic_blend", None)
                if callable(blend) and self._perform("automatic_whole_blend", blend):
                    self._perform("selection", e.select)
                    continue
                # Deferred branches may become expandable after an independent
                # check, including during an API outage.
                if self._perform("secondary_validation", e._automatic_recipe_checks, final=False):
                    self.midsearch_checks += 1
                    self._perform("selection", e.select)
                    continue
                recovery = e.planner.recovery_status() if hasattr(e.planner, "recovery_status") else {}
                delay = float(recovery.get("next_retry_seconds", 0.))
                recovery_reason = recovery.get("block_reason")
                budget_reason = recovery.get("request_policy", {}).get("block_reason")
                budget_blocked = any(reason in {"failed_wall_budget_deferred",
                    "failed_wall_budget_exhausted", "review_failed_wall_budget_exhausted"}
                    for reason in (recovery_reason, budget_reason))
                # A run-level failure allowance can unlock much later. It is
                # not a transport cooldown and does not justify idle waiting
                # after all currently actionable model work is exhausted.
                # Check the nested policy too: a simultaneous short transport
                # cooldown can mask its budget reason at the top level.
                if (not budget_blocked and recovery_reason in {"provider_cooldown", "role_cooldown"}
                        and 0. < delay <= 60.
                        and e.remaining() - e._search_reserve() > delay + 25.):
                    time.sleep(min(delay, .25))
                    continue
                if (getattr(e.graph, "has_pending_expansion", False)
                        or (not budget_blocked and self._can_retry())
                        or (len(e.records), len(e.research_results)) != evidence_before):
                    self.expansion_continuations += 1
                    continue
                self.stop_reason = ("finalization_reserve" if e.remaining() <= e._search_reserve() + 8.
                                    else "no_ready_action_planner_failure_budget" if budget_blocked
                                    else "candidate_space_exhausted")
                e.journal.emit("sequential_idle_decision", reason=self.stop_reason,
                    remaining_seconds=e.remaining(), search_reserve_seconds=e._search_reserve(),
                    primary_allowance_seconds=min(e.config.trial_seconds,
                        max(0., e.remaining() - e._search_reserve() - 3.)),
                    pending_candidates=getattr(e.graph, "pending_count", None),
                    planner_recovery_seconds=delay,
                    planner_recovery_reason=recovery_reason,
                    planner_failure_budget_reason=budget_reason,
                    planner_budget_wait_skipped=budget_blocked,
                    automatic_blend_attempted=getattr(e, "_automatic_blend_attempted", False))
                break
            candidate = self._generate_features(candidate)
            if candidate is None:
                continue
            screened = self._screen(candidate)
            if screened and screened.get("action") == "stop_screening":
                e.graph.discard(candidate, split_hash=e.split_hash, reason="paired_subset_screening_deferred")
                e.graph.release_unattempted(candidate)
                self._perform("planning", e._ask, idle=True)
                continue
            self._fit(candidate, screened)
            if self.stop_reason:
                break
            self._check_candidates()
            if e.config.llm_loop == "legacy" and e.planner.available and len(e.records) % 3 == 0:
                self._perform("planning", e._ask)
        if self.stop_reason is None:
            self.stop_reason = "explicit_primary_limit" if e.config.primary_limit_source == "explicit" else "emergency_primary_limit"
        e.journal.emit("sequential_search_stopped", **self.summary())
        atomic_json(e.directory / "sequential_search.json", self.summary())

    def summary(self):
        return {"architecture": "sequential_v35", "execution": "sync",
            "concurrent_planning": False, "stop_reason": self.stop_reason,
            "phase_seconds": {key: round(value, 6) for key, value in self.phase_seconds.items()},
            "phase_count_scope": "synchronous_owner_invocations_not_physical_fits_or_http_requests",
            "phase_seconds_scope": "inclusive_owner_wall_not_disjoint_physical_stage_totals",
            "phase_counts": dict(self.phase_counts), "midsearch_checks": self.midsearch_checks,
            "expansion_continuations": self.expansion_continuations,
            "remaining_seconds": self.e.remaining()}
