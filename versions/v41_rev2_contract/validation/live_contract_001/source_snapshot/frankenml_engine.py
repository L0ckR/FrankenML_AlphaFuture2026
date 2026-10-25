"""Deadline-aware experiment orchestration and trusted validation."""
from __future__ import annotations

import copy
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import json
import math
import os
import pickle
from pathlib import Path
import signal
import sys
import time
import traceback

import numpy as np
import pandas as pd

from frankenml_config import Config
from frankenml_data import load_task, make_split
from frankenml_ensemble import (convex_ensemble, incremental_ensemble, guarded_postprocess,
                               apply_postprocess, query_rank_normalize)
from frankenml_journal import Journal, atomic_json, fingerprint
from frankenml_llm import Planner, compact_experiment
from frankenml_metrics import score_predictions, validate_predictions, write_submission, metric_summary, direction
from frankenml_sandbox import run_worker
from frankenml_search import ExperimentGraph, sanitize, text_portfolio, recipe_lineage
from frankenml_hypotheses import temporal_history_hypotheses
from frankenml_submission_state import (new_run_id, run_directory, file_sha256, write_state,
                                      validate_fit_provenance, validate_member_weights, fit_capacity_incomplete)
from frankenml_diagnostics import feature_delta, feature_error_slices, query_error_summary
from frankenml_candidates import effective_config, effective_diff, semantic_fingerprint
from frankenml_anomaly import anomaly_diagnostics, exploratory_anomaly_selection
from frankenml_ranking import make_ranking_confirmation_split, paired_query_comparison, ranking_confirmation_decision
from frankenml_validation import secondary_splits, summarize_paired_folds
from frankenml_secondary_budget import plan_secondary_fits, remember_secondary_fit, completed_secondary_fit, cached_secondary_fit
from frankenml_skills import experiment_ledger, validate_research_action
from frankenml_exploration import inspect_distributions
from frankenml_evidence_memory import inspect_generated_code, sha256 as evidence_sha256
from frankenml_confirmation import reserve_supervised_confirmation, supervised_confirmation_decision
from frankenml_decisions import build_decision_state, candidate_decision, execution_validity_issues
from frankenml_sequential import SequentialSearch
from frankenml_sequential_validation import assess_reserve_retention, adaptive_selection_guard
from frankenml_screening_runtime import HypothesisScreening
from frankenml_preflight import AdmissionRejected, exact_oof_admission, requires_oof


class Engine:
    def __init__(self, task_path: Path, start: float, run_id: str | None = None):
        self.start = start
        self.config = Config.from_env()
        self.deadline = start + self.config.seconds - min(8., self.config.seconds * .08)
        self.package_root = Path(__file__).resolve().parent
        self.task = load_task(task_path)
        self.run_id = run_id or new_run_id()
        self.directory = run_directory(self.task.task_path, self.run_id)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.task_sha256 = file_sha256(self.task.task_path)
        self.journal = Journal(self.directory, start)
        self.train_idx, self.valid_idx, self.split_info = make_split(self.task, seed=self.config.seed)
        self.confirmation_idx = np.empty(0, dtype=np.int64)
        self.confirmation_predictions = {}
        self.confirmation_units = np.empty(0, dtype=np.int64)
        self._incremental_selection_enabled = True
        self._ensemble_champions = {}
        self._supervised_guard_enabled = self.task.task_type in {"classification", "regression"}
        if self._supervised_guard_enabled:
            development, reserved, units, confirmation = reserve_supervised_confirmation(
                self.task.X, self.split_info, groups=self.task.groups, seed=self.config.seed,
                temporal_policy="conditional_future_period")
            if len(reserved):
                # Choose the reserve policy before any model scores. It may
                # not consume most of the fit history merely to create another
                # partition. X-only retention and chronology decide once.
                view = replace(self.task, X=self.task.X.iloc[development].reset_index(drop=True),
                    y=self.task.y[development],
                    groups=None if self.task.groups is None else self.task.groups[development])
                try:
                    fit, validation, info = make_split(view, seed=self.config.seed)
                    retention = assess_reserve_retention(self.task.X, self.train_idx,
                        development[fit], development[validation], reserved, self.split_info,
                        groups=self.task.groups)
                    if (str(self.split_info.get("kind", "")).startswith("temporal") and
                            (not str(info.get("kind", "")).startswith("temporal")
                             or info.get("details", {}).get("column") != self.split_info["details"]["column"])):
                        retention.update(use_reserve=False, reason="prospective_temporal_semantics_changed")
                except (ValueError, TypeError, KeyError) as error:
                    retention = {"use_reserve": False, "model_scores_used": False,
                        "assignment_uses_labels": False,
                        "reason": "infeasible_prospective_development_split",
                        "error_type": type(error).__name__}
                if retention["use_reserve"]:
                    self.train_idx, self.valid_idx = development[fit], development[validation]
                    self.confirmation_idx, self.confirmation_units = reserved, units
                    self.split_info = info
                    confirmation = {**confirmation, "retention_policy": retention}
                else:
                    confirmation = {**confirmation, "enabled": False,
                        "reason": retention["reason"], "retention_policy": retention,
                        "abandoned_assignment_sha256": confirmation.get("split_hash"),
                        "confirmation_rows": 0, "confirmation_units": 0,
                        "development_rows": len(self.task.X),
                        "label_access": "adaptive_development_only_no_independent_confirmation"}
            if not len(self.confirmation_idx):
                confirmation["selection_evidence"] = "adaptive_development_only_no_independent_confirmation"
            self.split_info["confirmation"] = confirmation
            self.split_info["n_confirmation"] = int(len(self.confirmation_idx))
            self.split_info["excluded_rows"] = int(len(self.task.X) - len(self.train_idx)
                - len(self.valid_idx) - len(self.confirmation_idx))
        if self.task.task_type == "ranking":
            self.train_idx, self.confirmation_idx, confirmation = make_ranking_confirmation_split(
                self.train_idx, self.valid_idx, self.task.groups, seed=self.config.seed)
            self.split_info["confirmation"] = confirmation
            if len(self.confirmation_idx):
                # The original profile predates the reservation. Recompute its
                # only target-derived fields without any reserved labels before
                # a planner, generated-feature hypothesis or journal can see it.
                fit_target = self.task.y[self.train_idx]
                self.task.profile["target_summary"] = {
                    "type": "ranking", "scope": "search_training_only",
                    "mean": float(fit_target.mean()), "std": float(fit_target.std()),
                    "quantiles": {str(q): float(np.quantile(fit_target, q))
                                  for q in (0, .01, .1, .5, .9, .99, 1)}}
                hashes = pd.util.hash_pandas_object(self.task.X.iloc[self.train_idx], index=False).to_numpy()
                conflicts = pd.DataFrame({"group": hashes, "target": fit_target}).groupby("group")["target"].nunique()
                self.task.profile["duplicates"]["conflicting_target_groups"] = int((conflicts > 1).sum())
                self.task.profile["duplicates"]["target_conflict_scope"] = "search_training_only"
                self.split_info["target_distribution"]["train"] = {
                    "mean": float(fit_target.mean()), "std": float(fit_target.std())}
                self.split_info["n_train"] = int(len(self.train_idx))
                self.split_info["n_confirmation"] = int(len(self.confirmation_idx))
                self.split_info["excluded_rows"] = int(len(self.task.X) - len(self.train_idx)
                                                       - len(self.valid_idx) - len(self.confirmation_idx))
                self.split_info["details"]["original_train_queries"] = confirmation["original_train_queries"]
                self.split_info["details"]["train_queries"] = confirmation["fit_queries"]
        if self.task.y is not None:
            # Profiles and class priors must not reveal any reserved labels.
            fit_target = self.task.y[self.train_idx]
            if self.task.task_type == "classification":
                counts = np.bincount(fit_target.astype(int), minlength=len(self.task.classes))
                self.task.profile["target_summary"] = {
                    "type": "classification", "scope": "search_training_only",
                    "n_classes": len(self.task.classes),
                    "class_counts": [{"class_index": i, "class_label": k, "count": int(v)}
                                     for i, (k, v) in enumerate(zip(self.task.classes, counts))]}
            else:
                self.task.profile["target_summary"] = {
                    "type": self.task.task_type, "scope": "search_training_only",
                    "mean": float(fit_target.mean()), "std": float(fit_target.std()),
                    "quantiles": {str(q): float(np.quantile(fit_target, q))
                                  for q in (0, .01, .1, .5, .9, .99, 1)}}
            hashes = pd.util.hash_pandas_object(self.task.X.iloc[self.train_idx], index=False).to_numpy()
            conflicts = pd.DataFrame({"group": hashes, "target": fit_target}).groupby("group")["target"].nunique()
            self.task.profile.setdefault("duplicates", {}).update(
                conflicting_target_groups=int((conflicts > 1).sum()), target_conflict_scope="search_training_only")
        self.split_hash = hashlib.sha256(np.asarray(self.train_idx, dtype=np.int64).tobytes() +
                                         np.asarray(self.valid_idx, dtype=np.int64).tobytes() +
                                         np.asarray(self.confirmation_idx, dtype=np.int64).tobytes()).hexdigest()
        if len(self.confirmation_idx):
            self.split_info["pre_confirmation_split_hash"] = self.split_info["split_hash"]
            self.split_info["split_hash"] = self.split_hash
        np.savez_compressed(self.directory / "split.npz", train_idx=self.train_idx, valid_idx=self.valid_idx,
                            confirmation_idx=self.confirmation_idx)
        self.y_valid = self.task.y[self.valid_idx] if self.task.y is not None else None
        self.selection_metric = self.task.metric
        if self.task.task_type == "clustering":
            from frankenml_special_models import clustering_geometry
            self.cluster_geometry, self.cluster_geometry_indices = clustering_geometry(
                self.task.X.iloc[self.train_idx], self.task.X.iloc[self.valid_idx],
                self.task.task_metadata, self.config.seed)
            if self.selection_metric in {"adjusted_rand", "normalized_mutual_info"}:
                self.selection_metric = "silhouette"
        if self.task.task_type == "anomaly_detection":
            self.selection_metric = None
        self.graph = ExperimentGraph(self.task.task_type, self.task.metric, self.config.policy, self.config.seed,
                                     llm_loop=self.config.llm_loop,
                                     task_metadata=self.task.task_metadata,
                                     allow_compound_history_features=self._known_category_support(self.task.profile))
        if self.task.task_metadata.get("text_columns") and self.task.task_type in {"classification", "regression"}:
            self.graph.drafts[:0] = text_portfolio()
        if self.task.task_type == "clustering":
            k = self.task.task_metadata.get("n_clusters")
            for recipe in self.graph.drafts:
                recipe["params"]["n_clusters"] = k or min(recipe["params"]["n_clusters"], max(2, len(self.train_idx) - 1))
            self.graph.drafts = list({fingerprint(r): r for r in self.graph.drafts}.values())
        self.task.profile["selection_metric"] = self.selection_metric
        import importlib.util
        self.task.profile["runtime_family_availability"] = {"tabm": {
            "available": importlib.util.find_spec("torch") is not None,
            "availability_scope": "module discovery only; working runtime checked inside fit worker",
            "dependency": "torch==2.5.1", "device": "cpu", "optional": True,
            "no_runtime_downloads": True,
            "task_types": ["classification", "regression"],
            "text_support": "categorical treatment only; text_linear provides sparse text features"}}
        self.task.profile["selection_kind"] = ("bounded_label_free_exploration" if self.task.task_type == "anomaly_detection"
                                                else "fixed_geometry_validation" if self.task.task_type == "clustering"
                                                else "query_group_validation" if self.task.task_type == "ranking"
                                                else "supervised_validation")
        self.task.profile["compound_history_features"] = {
            "allowed": self.graph.allow_compound_history_features,
            "rule": "Observed marginal test categories, including missingness, must have training support; this does not guarantee support for category combinations; no test labels are used",
        }
        history_recipes, history_evidence = temporal_history_hypotheses(self.task, self.split_info, self.graph.drafts)
        if os.environ.get("FRANKEN_TEMPORAL_HISTORY", "1") == "0":
            history_recipes = []
        self.graph.drafts[3:3] = history_recipes
        self.initial_recipe_keys = {self.graph.semantic_fingerprint(r) for r in self.graph.drafts}
        self.task.profile["temporal_history_hypothesis"] = history_evidence
        self.records = []
        self.research_results = []
        self.research_cache = {}
        self.research_fit_cache = {}
        self.secondary_fits_attempted = 0
        self.max_secondary_fits = self.config.max_secondary_fits
        if self.task.task_type == "classification":
            from frankenml_ambiguity import classification_ambiguity
            self.task.profile["training_label_ambiguity"] = classification_ambiguity(
                self.task.X.iloc[self.train_idx],
                np.asarray(self.task.classes, dtype=object)[self.task.y[self.train_idx]], seed=self.config.seed)
        self.successes = []
        self.feature_cache = {}
        self.best_state = None
        self.peak_worker_mb = 0.
        self.first_submission_seconds = None
        self.last_submission_seconds = None
        self.submission_state = None
        self.refit_records = []
        self.refitted_models = {}
        self._last_plan_record_count = -10
        self._last_plan_research_count = 0
        self._last_plan_primary_count = 0
        self._admission_anchor_id = None
        self._planning_rounds = 0
        self._proposals_enqueued = 0
        self._planning_skipped_pending = 0
        self._coding_phase_attempted = False
        self._coding_phase_budget_released = False
        self._coding_phase_outcome = "not_started"
        self.planner = Planner(
            task={"description": self.task.description, "task_type": self.task.task_type,
                  "research_contract": "verified_evidence_v1",
                  "target": self.task.target, "metric": self.task.metric,
                  "selection_metric": self.selection_metric, "task_metadata": self.task.task_metadata,
                  "classes": self.task.classes, "validation": self.split_info},
            work_dir=self.directory, deadline=self.deadline, enabled=self.config.llm,
            loop=self.config.llm_loop, features_enabled=self.config.llm_features,
            api_format=self.config.llm_api_format, budget_mode=self.config.budget_mode)
        self.llm_initially_available = self.planner.available
        self.journal.emit("task_loaded", target=self.task.target, metric=self.task.metric,
                          task_type=self.task.task_type, train_rows=len(self.task.X),
                          test_rows=len(self.task.X_test), llm_available=self.planner.available,
                          policy=self.config.policy, validation=self.split_info, split_hash=self.split_hash)
        atomic_json(self.directory / "profile.json", self.task.profile)
        atomic_json(self.directory / "config.json", self.config.__dict__)
        self._fallback()
        self.screening = HypothesisScreening(self)

    @staticmethod
    def _known_category_support(profile):
        """Enable compound history features only with marginal category support.

        Frequency crosses can amplify category shortcuts on cold-start rows.
        This check uses the existing feature-only train/test profile and never
        reads test labels or a dataset-specific column name.
        """
        columns = profile.get("shift", {}).get("categorical")
        if not isinstance(columns, list):
            return False
        if not all(row.get("unseen_test_fraction") == 0 for row in columns):
            return False
        # The profile's unseen-value fraction excludes NaN, while the feature
        # builder treats missingness as a category. Check its support separately.
        missing = profile.get("missing", {})
        for column in profile.get("categorical_columns", []):
            fractions = missing.get(column, {})
            if (fractions.get("test_fraction", 0) > 0
                    and fractions.get("train_fraction", 0) == 0):
                return False
        return True

    def remaining(self):
        return max(0., self.deadline - time.monotonic())

    def _write(self, prediction, source, score=None, members=None):
        prediction = validate_predictions(prediction, len(self.task.X_test),
                                          self.task.task_type, len(self.task.classes))
        trained = source != "emergency_prior"
        if source not in {"emergency_prior", "selected_validation_models", "full_data_refit"}:
            raise ValueError("Unknown prediction origin")
        evidence_members = []
        if trained:
            validate_member_weights(members)
            successful = {record["trial_id"]: record for record, _, _ in self.successes}
            if not members:
                raise RuntimeError("A trained submission must identify selected successful models")
            for member in members:
                trial_id = member["trial_id"]
                full = source == "full_data_refit"
                record = self.refitted_models.get(trial_id) if full else successful.get(trial_id)
                if (record is None or record.get("status") != "ok"
                        or record.get("training_completed") is not True):
                    raise RuntimeError("Selected prediction has no confirmed successful model fit")
                expected = self.directory / ("refits" if full else "trials") / ("refit_" + trial_id if full else trial_id)
                if Path(record["path"]).resolve() != expected.resolve():
                    raise RuntimeError("Selected model belongs to a different run")
                fit_id = "refit_" + trial_id if full else trial_id
                validate_fit_provenance(record, fit_id, full=full)
                saved = json.loads((expected / "evidence.json").read_text())
                validate_fit_provenance(saved, fit_id, full=full)
                if evidence_sha256(saved) != evidence_sha256(record):
                    raise RuntimeError("Selected model record differs from its saved worker evidence")
                evidence_members.append({"trial_id": trial_id, "weight": float(member["weight"]),
                    "full_data_refit": full,
                    "fit_evidence_sha256": file_sha256(expected / "evidence.json")})
        # A prior remains useful as a diagnostic, but is never published to the
        # grader's declared submission path or described as a completed model.
        destination = self.task.output_path if trained else self.directory / "emergency_prior.csv"
        path = write_submission(self.task, prediction, path=destination)
        refits = sum(member["full_data_refit"] for member in evidence_members)
        self.submission_state = write_state(self.directory / "submission_state.json", {
            "run_id": self.run_id, "task_path": str(self.task.task_path),
            "task_sha256": self.task_sha256, "output_path": str(self.task.output_path),
            "artifact_path": str(path), "written_at_unix": time.time(),
            "csv_sha256": file_sha256(path), "csv_bytes": path.stat().st_size,
            "rows": len(prediction), "columns": list(self.task.sample_submission.columns),
            "source": source, "trained_prediction": trained, "members": evidence_members,
            "refits_successful": refits,
            "full_refit_complete": bool(trained and refits == len(evidence_members)),
        })
        elapsed = time.monotonic() - self.start
        if trained and self.first_submission_seconds is None:
            self.first_submission_seconds = elapsed
        if trained:
            self.last_submission_seconds = elapsed
        self.journal.emit("submission_written" if trained else "diagnostic_prior_written",
                          source=source, score=score, rows=len(prediction),
                          trained_prediction=trained, selected_models=len(evidence_members),
                          refits_successful=refits, csv_sha256=self.submission_state["csv_sha256"])
        return path

    def _fallback(self):
        if self.task.task_type in {"clustering", "anomaly_detection", "ranking"}:
            return
        if self.task.task_type == "classification":
            counts = np.bincount(self.task.y[self.train_idx].astype(int), minlength=len(self.task.classes)).astype(float)
            prediction = np.tile(counts / counts.sum(), (len(self.task.X_test), 1))
        else:
            point = np.median(self.task.y[self.train_idx]) if self.task.metric == "mae" else np.mean(self.task.y[self.train_idx])
            prediction = np.full(len(self.task.X_test), point, dtype=float)
        self._write(prediction, "emergency_prior")

    def _frames(self, candidate, full=False, evaluation=None, allowance=None):
        if candidate.get("family") == "llm_ensemble":
            # Generated programs remain in the existing isolated transformer.
            # The trusted model worker receives only materialized data views.
            from frankenml_candidates import normalize_ensemble_spec
            from frankenml_stacking import pack_ensemble_views
            spec = normalize_ensemble_spec(candidate["ensemble"], task_type=self.task.task_type)
            started = time.monotonic()
            raw = self._frames({}, full, evaluation=evaluation, allowance=allowance)
            member_views = []
            for member in spec["members"]:
                remaining = None if allowance is None else allowance - (time.monotonic() - started)
                if remaining is not None and remaining <= .5:
                    raise TimeoutError("Ensemble feature preparation exhausted its allocated time")
                member_views.append(self._frames(member["recipe"], full,
                    evaluation=evaluation, allowance=remaining))
            return [pack_ensemble_views(frame, [views[i] for views in member_views])
                    for i, frame in enumerate(raw)]
        split_hash = self.split_hash if evaluation is None else evaluation["split_hash"]
        code = candidate.get("feature_code")
        code_key = hashlib.sha256(code.encode()).hexdigest() + ("full" if full else split_hash) if code else None
        if code_key in self.feature_cache:
            # Refresh insertion order for bounded least-recently-used storage.
            result = self.feature_cache.pop(code_key)
            self.feature_cache[code_key] = result
            return result
        train_idx = self.train_idx if evaluation is None else evaluation["train_idx"]
        valid_idx = self.valid_idx if evaluation is None else evaluation["valid_idx"]
        test_frame = self.task.X_test if evaluation is None else self.task.X.iloc[valid_idx].reset_index(drop=True)
        if full:
            frames = [self.task.X.copy(), test_frame.copy()]
        else:
            frames = [self.task.X.iloc[train_idx].reset_index(drop=True),
                      self.task.X.iloc[valid_idx].reset_index(drop=True), test_frame.copy()]
            if evaluation is None and len(getattr(self, "confirmation_idx", ())):
                frames.insert(-1, self.task.X.iloc[self.confirmation_idx].reset_index(drop=True))
        if not code:
            return frames
        from frankenml_sandbox import transform_features_isolated
        feature_seconds = min(45., self.remaining() - 10.,
                              float(allowance) if allowance is not None else float("inf"))
        if feature_seconds <= .5:
            raise TimeoutError("Insufficient allocated time for generated feature transform")
        transformed = transform_features_isolated(code=code, frames=frames,
            timeout_seconds=feature_seconds,
            memory_mb=min(self.config.memory_mb - 256, 6000), threads=self.config.threads,
            work_dir=self.directory)
        if transformed.get("status") != "ok":
            raise RuntimeError("Feature module rejected: " + str(transformed.get("error", transformed.get("stderr_tail", transformed.get("status")))))
        result = transformed["frames"]
        if len(result) != len(frames):
            raise ValueError("Feature program changed the number of datasets")
        expected = None
        for old, new in zip(frames, result):
            if not isinstance(new, pd.DataFrame) or len(new) != len(old):
                raise ValueError("Feature program changed row count/type")
            if not new.index.equals(old.index):
                raise ValueError("Feature program changed row order/index")
            if new.columns.duplicated().any() or new.shape[1] < 1 or new.shape[1] > max(512, 4 * old.shape[1]):
                raise ValueError("Invalid number or names of generated features")
            if expected is not None and list(new.columns) != expected:
                raise ValueError("Feature schemas differ between train/validation/test")
            # The isolated transport deliberately uses JSON. Restore explicit
            # dictionary categories on retained columns after JSON decoding;
            # otherwise numeric category codes become continuous features.
            for column in old.columns.intersection(new.columns):
                if isinstance(old[column].dtype, pd.CategoricalDtype):
                    new[column] = pd.Categorical(new[column], ordered=old[column].cat.ordered)
            new.attrs["text_columns"] = [c for c in old.attrs.get("text_columns", []) if c in new]
            expected = list(new.columns)
        for frame in result:
            frame.attrs["frankenml_feature_isolation"] = copy.deepcopy(
                transformed.get("isolation", {"sandboxed": transformed.get("sandboxed")}))
        if not full and evaluation is None and hasattr(self.graph, "set_feature_profile"):
            from frankenml_features import feature_search_profile
            self.graph.set_feature_profile(feature_search_profile(result[0]), feature_code=code)
        # Generated transformations can each contain several complete copies of
        # a large dataset. Keep cache RAM bounded independently of trial count.
        cache_budget = min(2048., max(64., self.config.memory_mb * .08)) * 1024 ** 2
        size = sum(frame.memory_usage(index=True, deep=True).sum() for frame in result)
        while self.feature_cache and size + sum(
                frame.memory_usage(index=True, deep=True).sum()
                for cached in self.feature_cache.values() for frame in cached) > cache_budget:
            self.feature_cache.pop(next(iter(self.feature_cache)))
        if size <= cache_budget:
            self.feature_cache[code_key] = result
        self.journal.emit("feature_module_checked", code_hash=code_key,
                          isolation=transformed.get("isolation", transformed.get("sandboxed")), columns=len(expected))
        return result

    def run_trial(self, candidate: dict, trial_id: str, allowance: float, full=False, evaluation=None):
        if not full and (getattr(self, "_supervised_confirmation_consumed", False)
                         or getattr(self, "_ranking_selection_lock", None)):
            raise RuntimeError("Adaptive fits are closed after final confirmation")
        if full and evaluation is not None:
            raise ValueError("A secondary diagnostic fit cannot be a full refit")
        train_idx = self.train_idx if evaluation is None else evaluation["train_idx"]
        valid_idx = self.valid_idx if evaluation is None else evaluation["valid_idx"]
        split_hash = self.split_hash if evaluation is None else evaluation["split_hash"]
        y_valid = self.y_valid if evaluation is None else self.task.y[valid_idx]
        confirmation_idx = self.confirmation_idx if evaluation is None else []
        test_rows = len(self.task.X_test) if evaluation is None else len(valid_idx)
        started = time.monotonic()
        screening = evaluation is not None and evaluation.get("purpose") == "hypothesis_screening"
        directory = self.directory / ("screen_fits" if screening else "research_fits" if evaluation is not None else "refits" if full else "trials") / trial_id
        directory.mkdir(parents=True, exist_ok=True)
        record = {"trial_id": trial_id, "candidate": candidate, "fingerprint": fingerprint(candidate),
                  "effective_config": self.graph.effective_config(candidate),
                  "semantic_fingerprint": self.graph.semantic_fingerprint(candidate),
                  "split_hash": "full_training" if full else split_hash,
                  "status": "failed", "score": None, "utility": None, "path": str(directory),
                  "origin": "llm" if candidate.get("origin") == "llm" else "builtin",
                  "purpose": "hypothesis_screening" if screening else "secondary_validation" if evaluation is not None else "full_refit" if full else "primary_search",
                  "feature_requested": bool(candidate.get("feature_request") or candidate.get("feature_code")
                                             or candidate.get("feature_code_rejected")),
                  "feature_execution_attempted": False, "feature_executed": False,
                  "feature_applied": False, "feature_cached": False, "training_started": False,
                  "training_completed": False, "worker_started": False}
        record["execution_settings"] = {"seed": self.config.seed, "threads": self.config.threads,
            "memory_mb": self.config.memory_mb, "time_cap_seconds": allowance}
        if screening:
            if (not np.array_equal(np.asarray(valid_idx), np.asarray(self.valid_idx))
                    or not set(map(int, train_idx)).issubset(set(map(int, self.train_idx)))
                    or len(train_idx) >= len(self.train_idx)):
                raise ValueError("Screening requires a strict primary-training subset and the unchanged primary validation")
            record["fidelity"] = {key: evaluation.get(key) for key in (
                "plan_sha256", "rung_id", "train_indices_sha256", "valid_indices_sha256",
                "actual_fraction", "train_rows", "full_fidelity")}
            record["publication_authorized"] = False
            split_path = directory / "screen_split.npz"
            np.savez_compressed(split_path, train_idx=np.asarray(train_idx, dtype=np.int64),
                                valid_idx=np.asarray(valid_idx, dtype=np.int64))
            record["fidelity"]["split_file_sha256"] = file_sha256(split_path)
        parent = next((r for r in self.records if r["trial_id"] == candidate.get("parent_id")), None)
        if parent is not None:
            record["effective_parent_diff"] = effective_diff(candidate, parent["candidate"],
                task_type=self.task.task_type, metric=self.task.metric, task_metadata=self.task.task_metadata)
        if candidate.get("generation_failure"):
            record["failure"] = copy.deepcopy(candidate["generation_failure"])
        if candidate.get("evidence_audit"):
            record["evidence_audit"] = copy.deepcopy(candidate["evidence_audit"])
        atomic_json(directory / "candidate.json", candidate)
        if candidate.get("feature_code"):
            (directory / "features.py").write_text(candidate["feature_code"], encoding="utf-8")
        try:
            if candidate.get("family") == "llm_ensemble":
                self._validate_ensemble_candidate(candidate)
            code = candidate.get("feature_code")
            if record["feature_requested"] and not self.config.llm_features:
                raise ValueError("Generated features are disabled; this candidate was not trained")
            if candidate.get("feature_request") and not code:
                raise ValueError("Unimplemented feature_request; model training skipped: " +
                                 str(candidate.get("feature_code_rejected", "no feature code available")))
            if candidate.get("feature_code_rejected") and not code:
                raise ValueError("Rejected feature code; model training skipped: " + str(candidate["feature_code_rejected"]))
            if code:
                digest = hashlib.sha256(code.encode()).hexdigest()
                cache_key = digest + ("full" if full else split_hash)
                record["feature_code_sha256"] = digest
                record["feature_cached"] = cache_key in self.feature_cache
                record["feature_execution_attempted"] = not record["feature_cached"]
            frames = self._frames(candidate, full, evaluation=evaluation,
                                  allowance=allowance - (time.monotonic() - started))
            if code:
                record["feature_executed"] = not record["feature_cached"]
                record["feature_applied"] = True
                record["feature_isolation"] = copy.deepcopy(frames[0].attrs.get("frankenml_feature_isolation"))
                original = self.task.X if full else self.task.X.iloc[train_idx]
                record["feature_delta"] = feature_delta(original, frames[0])
            payload = {"X_train": frames[0],
                       "y_train": (None if self.task.y is None else self.task.y if full else self.task.y[train_idx]),
                       "X_valid": None if full else frames[1],
                       "y_valid": None if full else y_valid,
                       "X_test": frames[-1]}
            if not full and len(confirmation_idx):
                payload["X_confirmation"] = frames[2]
            if self.task.groups is not None:
                payload["groups_train"] = self.task.groups if full else self.task.groups[train_idx]
                payload["groups_valid"] = None if full else self.task.groups[valid_idx]
            input_path = directory / "input.pkl"
            with input_path.open("wb") as out:
                pickle.dump(payload, out, protocol=pickle.HIGHEST_PROTOCOL)
            # Only vetted settings go to the trusted ML process; no generated code.
            trusted_candidate = copy.deepcopy({k: v for k, v in candidate.items() if k != "feature_code"})
            if candidate.get("family") == "llm_ensemble":
                # Never send a generated program into the trusted ML process,
                # including a nested member's program. Its SHA stays auditable.
                for member in trusted_candidate["ensemble"]["members"]:
                    member["recipe"].pop("feature_code", None)
            request = {"work_dir": str(directory), "package_root": str(self.package_root),
                       "task_type": self.task.task_type, "metric": self.task.metric,
                       "n_classes": len(self.task.classes), "candidate": trusted_candidate,
                       "seed": self.config.seed, "threads": self.config.threads,
                       "max_seconds": allowance, "save_model": full,
                       "toolkit_enabled": os.environ.get("FRANKEN_LLM_TOOLKIT", "1") != "0"}
            request["task_metadata"] = dict(self.task.task_metadata)
            if candidate.get("family") == "llm_ensemble" and str(self.split_info.get("kind", "")).startswith("temporal"):
                request["task_metadata"]["_ensemble_time_column"] = self.split_info["details"]["column"]
            atomic_json(directory / "request.json", request)
            # A complete, replayable program records what the agent actually ran.
            program = "from pathlib import Path\nfrom frankenml_worker import main\nmain(Path(__file__).with_name('request.json'))\n"
            (directory / "trial_program.py").write_text(program, encoding="utf-8")
            available = min(allowance - (time.monotonic() - started), self.remaining() - 3.)
            if available <= 1:
                raise TimeoutError("Insufficient remaining time to start the worker")
            execution = run_worker(directory / "request.json", directory, self.package_root,
                                   timeout_seconds=available, threads=self.config.threads,
                                   memory_mb=max(512, self.config.memory_mb - 768), generated_code=False)
            record["execution"] = execution
            record["worker_started"] = execution.get("returncode") is not None
            self.peak_worker_mb = max(self.peak_worker_mb, execution.get("peak_rss_mb", 0.))
            atomic_json(directory / "execution.json", execution)
            if execution.get("status") != "ok" or execution.get("returncode") != 0:
                record["status"] = execution.get("status", "failed")
                raise RuntimeError(execution.get("stderr_tail") or execution.get("stdout_tail") or str(execution))
            worker_result = json.loads((directory / "result.json").read_text())
            if worker_result.get("status") == "rejected":
                if (worker_result.get("training_started") is not False
                        or worker_result.get("training_completed") is not False
                        or worker_result.get("preparation_completed") is not True
                        or worker_result.get("prediction_artifacts_created") is not False
                        or worker_result.get("request_sha256") != file_sha256(directory / "request.json")
                        or (directory / "predictions.npz").exists() or (directory / "model.pkl").exists()):
                    raise ValueError("Invalid pre-fit rejection result or unexpected trained artifacts")
                record["preparation_completed"] = True
                record["worker_isolation"] = copy.deepcopy(worker_result.get("isolation"))
                record["admission_seconds"] = worker_result.get("admission_seconds")
                raise AdmissionRejected(worker_result["admission"])
            with np.load(directory / "predictions.npz", allow_pickle=False) as outputs:
                test_pred = validate_predictions(outputs["test_pred"], test_rows,
                                                 self.task.task_type, len(self.task.classes))
                valid_pred = None if full else validate_predictions(outputs["valid_pred"], len(valid_idx),
                                                 self.task.task_type, len(self.task.classes))
                if not full and len(confirmation_idx):
                    confirmation_pred = validate_predictions(outputs["confirmation_pred"], len(confirmation_idx),
                                                             self.task.task_type, len(self.task.classes))
                    self.confirmation_predictions[trial_id] = (query_rank_normalize(
                        confirmation_pred, self.task.groups[confirmation_idx])
                        if self.task.task_type == "ranking" else confirmation_pred)
            if self.task.task_type == "ranking":
                test_pred = query_rank_normalize(test_pred, self.task.test_groups)
                if valid_pred is not None:
                    valid_pred = query_rank_normalize(valid_pred, self.task.groups[valid_idx])
                record["prediction_transform"] = "per_query_average_percentile_rank"
            result = json.loads((directory / "result.json").read_text())
            if candidate.get("family") == "llm_ensemble":
                metadata = result.get("metadata") or {}
                if metadata.get("fit_capacity_complete") is not True or metadata.get("partial_publication_allowed") is not False:
                    raise ValueError("An incomplete ensemble worker result cannot enter selection")
            # A successful worker result confirms training occurred. Failed
            # worker startup/feature validation is not counted as model training.
            record["training_started"] = True
            record["training_completed"] = True
            record.update(status="ok", best_iteration=result.get("best_iteration"),
                          feature_importance=result.get("feature_importance"), metadata=result.get("metadata"),
                          worker_isolation=copy.deepcopy(result.get("isolation")))
            for key in ("actual_training_rows", "actual_training_target_rows", "actual_validation_rows", "actual_test_rows"):
                record[key] = result.get(key)
            if not full:
                if self.task.task_type == "anomaly_detection":
                    detail = anomaly_diagnostics(frames[0], frames[1], valid_pred,
                        baseline=self.successes[0][1] if self.successes else None,
                        probe=(result.get("metadata") or {}).get("perturbation_probe"))
                    record.update(score=None, utility=0., diagnostics={"selection_kind": "bounded_label_free_exploration",
                                  "external_metric_not_observable": self.task.metric, "labels_used": False, "anomaly": detail})
                elif self.task.task_type == "clustering":
                    score = score_predictions(None, valid_pred[self.cluster_geometry_indices], self.selection_metric,
                                              geometry=self.cluster_geometry)
                    record.update(score=score, utility=-score if direction(self.selection_metric) == "minimize" else score,
                                  diagnostics={"metric": self.selection_metric, "external_metric": self.task.metric,
                                      "geometry": self.task.task_metadata["evaluation_transform"],
                                      "scored_rows": len(self.cluster_geometry_indices), "labels_used": False})
                elif self.task.task_type == "ranking":
                    score = score_predictions(y_valid, valid_pred, self.task.metric, groups=self.task.groups[valid_idx])
                    record.update(score=score, utility=score, diagnostics={"metric": self.task.metric,
                                  "validation_queries": len(np.unique(self.task.groups[valid_idx]))})
                else:
                    score = float(score_predictions(y_valid, valid_pred, self.task.metric))
                    record.update(score=score, utility=-score if direction(self.task.metric) == "minimize" else score,
                                  diagnostics=metric_summary(y_valid, valid_pred, self.task.task_type,
                                                             self.task.metric, classes=self.task.classes))
                try:
                    if self.task.task_type in {"classification", "regression"}:
                        record["diagnostics"]["feature_error_slices"] = feature_error_slices(
                            self.task.X.iloc[train_idx], self.task.X.iloc[valid_idx],
                            y_valid, valid_pred, task_type=self.task.task_type, metric=self.task.metric,
                            text_columns=self.task.task_metadata.get("text_columns"),
                            feature_importance=record.get("feature_importance"))
                    elif self.task.task_type == "ranking":
                        record["diagnostics"]["query_error_summary"] = query_error_summary(
                            y_valid, valid_pred, self.task.groups[valid_idx], self.task.metric)
                        prior = next((p for r, p, _ in self.successes if r["trial_id"] == candidate.get("parent_id")), None)
                        if prior is not None:
                            record["diagnostics"]["paired_queries"] = paired_query_comparison(
                                y_valid, valid_pred, prior, self.task.groups[valid_idx], self.task.metric)
                except (ValueError, TypeError, KeyError, ArithmeticError) as exc:
                    record["diagnostics"]["feedback_unavailable"] = type(exc).__name__
            record["elapsed_seconds"] = time.monotonic() - started
            atomic_json(directory / "evidence.json", record)
            self.journal.emit("screen_fit_complete" if screening else "refit_complete" if full else "trial_complete", trial_id=trial_id,
                              family=candidate["family"], score=record["score"], status="ok",
                              origin=record["origin"], feature_requested=record["feature_requested"],
                              feature_executed=record["feature_executed"], feature_applied=record["feature_applied"],
                              training_started=record["training_started"],
                              seconds=record["elapsed_seconds"], best_iteration=record.get("best_iteration"))
            return record, valid_pred, test_pred
        except AdmissionRejected as exc:
            record.update(status="rejected", score=None, utility=None, admission=exc.evidence,
                error=str(exc), training_started=False, training_completed=False,
                elapsed_seconds=time.monotonic() - started)
            atomic_json(directory / "evidence.json", record)
            self.journal.emit("trial_rejected", trial_id=trial_id, family=candidate["family"],
                status="rejected", origin=record["origin"], reason=str(exc),
                worker_started=record["worker_started"], training_started=False,
                training_completed=False, quality_measured=False)
            return record, None, None
        except Exception as exc:
            if record["status"] == "ok":
                record["status"] = "failed"
            record["score"] = None
            record["utility"] = None
            record["elapsed_seconds"] = time.monotonic() - started
            record["error"] = str(exc)[-5500:]
            if "failure" not in record:
                category = ("feature_execution" if record["feature_execution_attempted"] and not record["feature_applied"]
                            else "worker_timeout" if record["status"] == "timeout"
                            else "worker_execution" if record["worker_started"]
                            else "configuration_or_budget")
                record["failure"] = {"category": category, "exception_type": type(exc).__name__,
                                     "stage": "fit" if record["worker_started"] else "pre_fit",
                                     "quality_measured": False, "message": record["error"][-1500:]}
            atomic_json(directory / "evidence.json", record)
            self.journal.emit("screen_fit_failed" if screening else "trial_failed", trial_id=trial_id, family=candidate["family"],
                              status=record["status"], origin=record["origin"],
                              feature_requested=record["feature_requested"], feature_executed=record["feature_executed"],
                              training_started=record["training_started"], error=record["error"][-1500:])
            return record, None, None
        finally:
            # Numerical evidence, predictions and configurations remain; raw labels
            # are not needlessly duplicated into every experiment artifact.
            if (directory / "input.pkl").exists():
                (directory / "input.pkl").unlink()

    def _champion_selection(self, indices, key):
        """Retain complementary predictions across expanding admissible pools.

        Only primary validation labels are used. A changed eligibility decision
        rebuilds the pool; previously rejected LLM ancestry cannot survive in
        an old set of weights. No confirmation labels enter this cache.
        """
        indices = sorted(set(indices))
        if not indices:
            return None
        cache = getattr(self, "_ensemble_champions", None)
        if cache is None:
            self._ensemble_champions = cache = {}
        ids = tuple(self.successes[i][0]["trial_id"] for i in indices)
        previous = cache.get(key)
        append = previous is not None and ids[:len(previous["ids"])] == previous["ids"]
        pending = indices[len(previous["ids"]):] if append else indices
        if append:
            partial = previous["selection"]
            weights = np.zeros(len(self.successes))
            weights[indices[:len(previous["ids"])]] = partial["weights"]
        else:
            weights = np.zeros(len(self.successes))
        for index in pending:
            # Validate/blend only active members and the new contender, not
            # every historical prediction array on every completed fit.
            active = np.flatnonzero(weights).tolist()
            compact = active + [index]
            seed = weights[active] if active else None
            local = incremental_ensemble(self.y_valid, [self.successes[i][1] for i in compact],
                self.task.metric, self.config.max_models, initial_weights=seed,
                new_indices=[len(active)],
                groups=self.task.groups[self.valid_idx] if self.task.task_type == "ranking" else None)
            weights[:] = 0.
            weights[compact] = local["weights"]
            partial = {**local, "weights": weights[indices].copy()}
        if pending:
            best = max(indices, key=lambda i: self.successes[i][0]["utility"])
            partial.update(single_best_index=indices.index(best),
                           single_best_score=self.successes[best][0]["score"])
            cache[key] = {"ids": ids, "selection": partial}
            atomic_json(self.directory / ("ensemble_champion_" + key + ".json"), {
                "scope": "adaptive_primary_validation_only", "score": partial["score"],
                "members": [{"trial_id": ids[i], "weight": float(w)}
                            for i, w in enumerate(partial["weights"]) if w > 1e-8],
                "eligible_trial_ids": list(ids), "confirmation_labels_used": False})
        weights = np.zeros(len(self.successes))
        weights[indices] = partial["weights"]
        return {**partial, "weights": weights,
                "single_best_index": indices[partial["single_best_index"]],
                "postprocess": {"kind": "identity"}}

    def _cached_decision_state(self):
        key = (len(self.records), len(self.research_results))
        previous = getattr(self, "_selection_decisions_cache", None)
        if previous is None or previous[0] != key:
            self._selection_decisions_cache = (key, self._decision_state())
        return self._selection_decisions_cache[1]

    def _admission_context(self):
        """Freeze one measured initial anchor before adaptive hypotheses start.

        The first three attempts are the predeclared portfolio, selected solely
        on development rows. Afterwards even builtin mutations need the same
        paired evidence as an LLM change. An unavailable canonical split never
        becomes permission to use random folds or sealed confirmation labels.
        """
        identity = getattr(self, "_admission_anchor_id", None)
        if identity is None:
            initial = [r for r in self.records[:3] if r.get("status") == "ok"
                and recipe_lineage(r, self.records)["pure_builtin"]]
            if not initial:
                initial = [r for r in self.records if r.get("status") == "ok"
                    and recipe_lineage(r, self.records)["pure_builtin"]][:1]
            if initial:
                identity = max(initial, key=lambda r: r["utility"])["trial_id"]
                if len(self.records) >= 3:
                    self._admission_anchor_id = identity
                    atomic_json(self.directory / "admission_anchor.json", {
                        "trial_id": identity, "policy": "best_success_of_first_three_predeclared_attempts",
                        "frozen_after_primary_attempts": len(self.records),
                        "confirmation_labels_used": False})
        folds, _ = self._secondary_plan()
        return {"anchor_trial_id": identity,
                "admission_split_hashes": [f["split_hash"] for f in folds]}

    def _selection_pools(self):
        context = self._admission_context()
        anchor = {i for i, (r, _, _) in enumerate(self.successes)
                  if r["trial_id"] == context["anchor_trial_id"]}
        state = self._cached_decision_state()
        anchor = {i for i in anchor if state is not None and
                  candidate_decision(self.successes[i][0]["candidate"], state)["eligible_for_final_comparison"]}
        eligible = set(anchor)
        if state is not None:
            eligible.update(i for i, (r, _, _) in enumerate(self.successes) if i not in anchor
                and candidate_decision(r["candidate"], state)["eligible_for_final_comparison"]
                and self._ensemble_members_eligible(r["candidate"], state))
        return anchor, eligible

    def _refresh_expansion_gate(self):
        """Successful primary recipes may be explored before final admission.

        Negative development evidence remains visible and publication still
        requires exact independent checks. Exploration is not an endorsement.
        """
        if not getattr(self, "_supervised_guard_enabled", False):
            return
        def gate(record):
            score = record.get("score")
            valid = (record.get("status") == "ok"
                and record.get("training_completed") is True
                and record.get("worker_started") is True
                and isinstance(score, (int, float)) and not isinstance(score, bool)
                and math.isfinite(score) and not execution_validity_issues(record))
            return {"allowed": valid,
                    "reason": "measured_valid_primary_for_exploration_only" if valid else "invalid_primary_execution"}
        if hasattr(self.graph, "set_expansion_gate"):
            measured = tuple(sorted(r["trial_id"] for r in self.records if gate(r)["allowed"]))
            self.graph.set_expansion_gate(gate, revision=("exploration_only", measured))

    def _selection_affordable(self, option):
        """A newly selected composition must fit the remaining full-refit budget."""
        if (not getattr(self, "_incremental_selection_enabled", False)
                or not self.config.refit or not hasattr(self, "_refit_cost_estimates")
                or not hasattr(self, "deadline")):
            return True
        cost = sum(self._refit_cost_estimates.get(r["trial_id"], float("inf"))
                   for weight, (r, _, _) in zip(option["weights"], self.successes) if weight > 1e-8)
        return cost <= max(0., self.remaining() - 10.)

    def _temporal_proposal_evidence(self, option, state):
        """Verify earlier rolling folds for each proposed LLM recipe, not claims."""
        if self.split_info.get("confirmation", {}).get("unit_kind") != "future_periods":
            return False
        if state is None:
            return False
        evidence = {r.get("trial_id"): r for r in self.research_results}
        for weight, (record, _, _) in zip(option["weights"], self.successes):
            if weight <= 1e-8 or record["trial_id"] == self._admission_context()["anchor_trial_id"]:
                continue
            receipt = candidate_decision(record["candidate"], state)
            if not receipt["eligible_for_final_comparison"]:
                return False
            verified = False
            for item in receipt.get("comparisons", []):
                result = evidence.get(item.get("research_id"))
                if item.get("state") != "secondary_confirmed" or result is None:
                    continue
                action = result.get("action", {})
                if (record["candidate"].get("feature_code")
                        and action.get("tool") != "ablate_feature_code"):
                    continue
                folds, metadata = self._secondary_plan(action)
                expected = {fold["split_hash"] for fold in folds}
                if (folds and metadata.get("kind") == "temporal_expanding"
                        and {fold.get("split_hash") for fold in item.get("folds", [])} == expected):
                    verified = True
                    break
            if not verified:
                return False
        return True

    def _secondary_plan(self, action=None):
        """Cache immutable development-only fold assignments, never outcomes."""
        action = action or {}
        key = (action.get("folds", 2), "folds" in action)
        cache = getattr(self, "_secondary_plan_cache", None)
        if cache is None:
            self._secondary_plan_cache = cache = {}
        if key not in cache:
            cache[key] = secondary_splits(self.task.X, self.task.y, self.task.task_type,
                self.train_idx, self.valid_idx, self.split_info, self.config.seed,
                max_folds=key[0], groups=self.task.groups, cv=key[1])
        return cache[key]

    def _ensemble_selection(self, indices, class_counts, groups):
        """Evaluate one final pool without changing search state or writing files."""
        partial = convex_ensemble(self.y_valid, [self.successes[i][1] for i in indices],
                                  self.task.metric, self.config.max_models,
                                  groups=groups if self.task.task_type == "ranking" else None)
        weights = np.zeros(len(self.successes))
        for i, weight in zip(indices, partial["weights"]):
            weights[i] = weight
        postprocess = guarded_postprocess(self.y_valid, partial["prediction"], self.task.metric,
                                         class_counts, self.config.seed, groups)
        prediction = apply_postprocess(partial["prediction"], postprocess)
        return {**partial, "weights": weights, "prediction": prediction,
                "score": float(score_predictions(self.y_valid, prediction, self.task.metric,
                    groups=groups if self.task.task_type == "ranking" else None)),
                "single_best_index": indices[partial["single_best_index"]],
                "postprocess": postprocess}

    def _incumbent_selection(self):
        """Reconstruct an actually materialized selection on the same inner rows."""
        if not self.best_state or not self.best_state.get("members"):
            return None
        lookup = {record["trial_id"]: i for i, (record, _, _) in enumerate(self.successes)}
        weights = np.zeros(len(self.successes))
        for member in self.best_state["members"]:
            if member["trial_id"] not in lookup:
                return None
            weights[lookup[member["trial_id"]]] += member["weight"]
        if not np.isfinite(weights).all() or np.any(weights < 0) or abs(weights.sum() - 1.) > 1e-8:
            return None
        prediction = np.zeros_like(self.successes[0][1], dtype=np.float64)
        for weight, (_, valid, _) in zip(weights, self.successes):
            if weight:
                prediction += weight * valid
        postprocess = copy.deepcopy(self.best_state.get("postprocess", {"kind": "identity"}))
        prediction = apply_postprocess(prediction, postprocess)
        return {"weights": weights, "prediction": prediction, "postprocess": postprocess,
                "score": float(score_predictions(self.y_valid, prediction, self.task.metric,
                    groups=self.task.groups[self.valid_idx] if self.task.task_type == "ranking" else None))}

    def _builtin_finalists(self):
        records = list(getattr(self, "records", [])) + [r for r, _, _ in self.successes]
        return sorted((i for i, (record, _, _) in enumerate(self.successes)
                       if recipe_lineage(record, records)["pure_builtin"]),
                      key=lambda i: -self.successes[i][0]["utility"])[:8]

    def _diverse_finalists(self, indices):
        """Supplement strong individual models with each family's best member."""
        result = list(indices)
        families = {self.successes[i][0]["candidate"]["family"] for i in result}
        ranking = sorted(range(len(self.successes)), key=lambda i: -self.successes[i][0]["utility"])
        for i in ranking:
            family = self.successes[i][0]["candidate"]["family"]
            if family not in families:
                result.append(i)
                families.add(family)
        return result

    def _decision_state(self):
        try:
            state = build_decision_state(self.records, self.research_results,
                task_type=self.task.task_type, metric=self.task.metric,
                task_metadata=self.task.task_metadata, **self._admission_context())
            atomic_json(self.directory / "decision_state.json", state)
            return state
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            self.journal.emit("decision_state_unavailable", error_type=type(error).__name__)
            return None

    def _automatic_recipe_checks(self, *, final=True):
        """Spend validation compute on attainable contenders, retaining guards."""
        if not getattr(self, "_supervised_guard_enabled", False) or len(self.records) < 3:
            return False
        context = self._admission_context()
        if not context["anchor_trial_id"] or not context["admission_split_hashes"]:
            return False
        completed = False
        contenders = self._pending_final_recipe_checks()
        phase = getattr(self, "_search_phase_accounting", {}).get("seconds", {})
        secondary = phase.get("secondary_validation", 0.)
        primary = phase.get("primary_fit", 0.)
        near_reserve = self.remaining() <= self._search_reserve() + 12.
        for record in contenders[:8]:
            if not final and not near_reserve:
                # Defer expensive admission until actual exploration has had
                # room to compare several alternatives. No quality gate waived.
                if len(self.records) - getattr(self, "_last_admission_primary_count", 3) < 3:
                    return completed
                estimate = self._recipe_check_budget(record)
                allowance = min(self.config.seconds * .25, max(self.config.seconds * .05, primary * .5))
                if secondary + estimate["estimated_seconds"] > allowance:
                    continue
            tools = ["validate_recipe_pair"] + (["ablate_feature_code"] if record["candidate"].get("feature_code") else [])
            for tool in tools:
                if self._recipe_check_attempted(record["trial_id"], tool, context["anchor_trial_id"]):
                    continue
                if (self.secondary_fits_attempted >= self.max_secondary_fits
                        or self.remaining() <= self.reserve() + self._review_wall_reserve() + 30.):
                    return completed
                action = {"tool": tool, "trial_id": record["trial_id"],
                    "reason": "Exact contender admission against the frozen anchor; code ablation when applicable"}
                if tool == "validate_recipe_pair":
                    action["baseline_trial_id"] = context["anchor_trial_id"]
                changed = self._research_action(action, automatic=True, followup=not final)
                completed = changed or completed
                if changed:
                    self._last_admission_primary_count = len(self.records)
                if not final:
                    return completed
                state = self._cached_decision_state()
                if state is None:
                    return completed
                current = candidate_decision(record["candidate"], state)
                if current.get("state") in {"rejected", "invalid"}:
                    break
        return completed

    def _automatic_blend_plan(self):
        """Propose one fixed whole recipe on primary predictions, never publish it.

        Individual quality negatives do not exclude valid ordinary components.
        All recipe/weight choices precede new paired checks and confirmation.
        """
        if (not getattr(self, "_supervised_guard_enabled", False) or not self.config.ensemble
                or getattr(self, "_automatic_blend_attempted", False)
                or getattr(self, "_supervised_confirmation_consumed", False)
                or len(self.records) >= self.config.max_trials or len(self.records) < 3):
            return None
        revision = (len(self.records), len(self.research_results))
        previous = getattr(self, "_automatic_blend_plan_cache", None)
        if previous is not None and previous[0] == revision:
            return previous[1]
        plan = None
        try:
            from frankenml_candidates import ENSEMBLE_BASE_FAMILIES
            from frankenml_ensemble_tools import resolve_automatic_blend
            ordinary = [i for i, (r, _, _) in enumerate(self.successes)
                if r["candidate"]["family"] in ENSEMBLE_BASE_FAMILIES
                and r.get("status") == "ok" and r.get("training_completed") is True
                and r.get("worker_started") is True and not execution_validity_issues(r)]
            ordered = sorted(ordinary, key=lambda i: -self.successes[i][0]["utility"])
            indices = ordered[:8]
            families = {self.successes[i][0]["candidate"]["family"] for i in indices}
            for i in ordered:
                family = self.successes[i][0]["candidate"]["family"]
                if family not in families:
                    indices.append(i); families.add(family)
            if len(indices) >= 2:
                proposal = convex_ensemble(self.y_valid, [self.successes[i][1] for i in indices],
                    self.task.metric, self.config.max_models)
                active = [(i, float(w)) for i, w in zip(indices, proposal["weights"]) if w > 1e-8]
                sign = -1. if direction(self.task.metric) == "minimize" else 1.
                if (len(active) >= 2 and sign * proposal["score"] >
                        max(self.successes[i][0]["utility"] for i in indices) + 1e-12):
                    candidate = resolve_automatic_blend(
                        [self.successes[i][0]["trial_id"] for i, _ in active],
                        [w for _, w in active], self.records, self.task.task_type)
                    self._validate_ensemble_candidate(candidate)
                    identity = semantic_fingerprint(candidate, task_type=self.task.task_type,
                        metric=self.task.metric, task_metadata=self.task.task_metadata)
                    seen = any(semantic_fingerprint(r["candidate"], task_type=self.task.task_type,
                        metric=self.task.metric, task_metadata=self.task.task_metadata) == identity
                        for r in self.records)
                    if not seen:
                        expected = max(5., float(self.graph.expected_cost(candidate)))
                        if not math.isfinite(expected):
                            raise ValueError("Automatic blend requires a finite measured cost estimate")
                        cap = min(float(self.config.trial_seconds), max(30., math.ceil(3. * expected + 10.)))
                        trial_id = f"t{len(self.records):03d}_{fingerprint(candidate)[:8]}"
                        pending = {"trial_id": trial_id, "candidate": candidate, "status": "planned",
                            "training_completed": False, "worker_started": False}
                        check = self._recipe_check_budget(pending)
                        refit = (1.5 * expected * max(1., len(self.task.X) / max(1, len(self.train_idx))) + 15.
                                 if self.config.refit else 0.)
                        plan = {"candidate": candidate, "trial_id": trial_id,
                            "recipe_fingerprint": identity, "primary_weights_score": float(proposal["score"]),
                            "primary_time_cap_seconds": cap, "expected_primary_seconds": expected,
                            "secondary_budget": check, "refit_reserve_seconds": refit,
                            "additional_dispatch_seconds": cap + check["dispatch_seconds"]
                                + max(5., .1 * check["estimated_seconds"]) + 10.,
                            "weights_locked_before_secondary": True, "confirmation_labels_used": False,
                            "publication_authorized": False, "initiator": "automatic_primary_weight_search"}
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            self.journal.emit("automatic_blend_plan_unavailable", reason=str(exc)[:300])
        self._automatic_blend_plan_cache = (revision, plan)
        return plan

    def _fit_automatic_blend(self):
        """Spend at most one preflighted attempt on a complete automatic recipe."""
        plan = self._automatic_blend_plan()
        if plan is None:
            return False
        required = (max(self.reserve(), plan["refit_reserve_seconds"]) + self._review_wall_reserve()
                    + plan["additional_dispatch_seconds"])
        check = plan["secondary_budget"]
        if (check["blocked_terminal_fits"] or check["required_new_fits"] >
                self.max_secondary_fits - self.secondary_fits_attempted or self.remaining() < required):
            self.journal.emit("automatic_blend_deferred", required_seconds=required,
                remaining_seconds=self.remaining(), reason="complete_primary_pair_and_refit_budget_required")
            return False
        self._automatic_blend_attempted = True
        atomic_json(self.directory / "automatic_ensemble_proposal.json", plan)
        record, valid, test = self.run_trial(copy.deepcopy(plan["candidate"]), plan["trial_id"],
            plan["primary_time_cap_seconds"])
        self.records.append(record)
        self.graph.observe(record)
        if record["status"] == "ok":
            self.successes.append((record, valid, test))
        atomic_json(self.directory / "trials.json", self.records)
        atomic_json(self.directory / "experiment_ledger.json", experiment_ledger(self.records))
        self.journal.emit("automatic_blend_primary_completed", trial_id=record["trial_id"],
            status=record["status"], origin="builtin", publication_authorized=False,
            secondary_validation_required=True)
        anchor_id = self._admission_context()["anchor_trial_id"]
        anchor = next(r for r in self.records if r["trial_id"] == anchor_id)
        if (completed_secondary_fit(record) and not execution_validity_issues(record)
                and record["utility"] > anchor["utility"] + 1e-12):
            self._automatic_recipe_refit_reserve = plan["refit_reserve_seconds"]
            try:
                self._research_action({"tool": "validate_recipe_pair", "trial_id": record["trial_id"],
                    "baseline_trial_id": anchor_id,
                    "reason": "Measure the exact automatic fixed blend, not its individual components"},
                    automatic=True)
            finally:
                self._automatic_recipe_refit_reserve = 0.
        return True

    def _supervised_final_selection(self):
        """Lock one measured challenger and the fixed anchor, then open y once."""
        if getattr(self, "_supervised_confirmation_consumed", False):
            raise RuntimeError("Supervised confirmation already consumed")
        builtin = self._builtin_finalists()
        if not builtin:
            raise RuntimeError("No pure builtin anchor is available for supervised publication")
        def pool(indices):
            # Every option is one measured recipe. An ensemble is represented
            # by its own atomic trial, never fresh weights over admitted parts.
            best = max(indices, key=lambda i: self.successes[i][0]["utility"])
            weights = np.zeros(len(self.successes)); weights[best] = 1.
            record, prediction, _ = self.successes[best]
            return {"weights": weights, "prediction": prediction, "score": record["score"],
                    "single_best_score": record["score"], "single_best_index": best,
                    "postprocess": {"kind": "identity"}}
        sign = -1. if direction(self.task.metric) == "minimize" else 1.
        def best_pool(allowed, key):
            ordered = sorted(allowed, key=lambda i: -self.successes[i][0]["utility"])
            chosen = pool(ordered)
            alternatives = []
            incumbent = self._incumbent_selection()
            if (incumbent is not None and np.count_nonzero(incumbent["weights"] > 1e-8) == 1
                    and incumbent.get("postprocess", {}).get("kind", "identity") == "identity"
                    and all(i in allowed for i, w in enumerate(incumbent["weights"]) if w > 1e-8)):
                alternatives.append({**chosen, **incumbent})
            options = [chosen] + alternatives
            if key == "builtin":
                # These prediction artifacts already exist. Lack of refit time
                # cannot justify replacing a measured better baseline with a
                # weaker cheap recipe: finalize can retain the trained champion.
                return max(options, key=lambda option: sign * option["score"])
            affordable = [option for option in options if self._selection_affordable(option)]
            if not affordable and getattr(self, "_incremental_selection_enabled", False):
                # Keep an affordable measured recipe when the strongest atomic
                # recipe became too expensive near the hard deadline.
                for index in ordered:
                    weights = np.zeros(len(self.successes)); weights[index] = 1.
                    record, prediction, _ = self.successes[index]
                    anchor = {"weights": weights, "prediction": prediction,
                        "score": record["score"], "single_best_score": record["score"],
                        "single_best_index": index, "postprocess": {"kind": "identity"}}
                    if self._selection_affordable(anchor):
                        affordable.append(anchor)
                        break
            # If no refit is affordable, preserve the trained selection; finalize
            # will retain it explicitly instead of publishing partial refits.
            chosen = max(affordable or options, key=lambda option: sign * option["score"])
            return chosen
        # Every alternative is an already measured atomic recipe. The guard
        # must not weaken its own fixed baseline.
        pure, eligible = self._selection_pools()
        if not pure:
            raise RuntimeError("Fixed anchor is invalid; no supervised model can be published")
        baseline = best_pool(pure, "builtin")
        state = self._cached_decision_state()
        eligible = set(pure)
        excluded = []
        if state is not None:
            for i, (record, _, _) in enumerate(self.successes):
                if i in pure:
                    continue
                receipt = candidate_decision(record["candidate"], state)
                if receipt["eligible_for_final_comparison"] and self._ensemble_members_eligible(record["candidate"], state):
                    eligible.add(i)
                else:
                    excluded.append({"trial_id": record["trial_id"],
                        **{key: receipt.get(key) for key in (
                            "recipe_fingerprint", "state", "reason_codes",
                            "code_ablation_state", "missing_evidence", "negative_ancestor_refs")}})
        else:
            excluded = [{"trial_id": record["trial_id"], "state": "inconclusive",
                         "reason_codes": ["decision_state_unavailable"]}
                        for i, (record, _, _) in enumerate(self.successes) if i not in pure]
        proposal = best_pool(eligible, "eligible")
        if (not self._selection_affordable(proposal)
                or sign * proposal["score"] <= sign * baseline["score"]):
            proposal = baseline
        def members(option):
            return [{"trial_id": r["trial_id"], "weight": float(w)}
                    for w, (r, _, _) in zip(option["weights"], self.successes) if w > 1e-8]
        locked = {"kind": ("single_reserved_supervised_confirmation" if len(self.confirmation_idx)
                           else "adaptive_development_selection"),
            "baseline_members": members(baseline), "proposal_members": members(proposal),
            "baseline_postprocess": copy.deepcopy(baseline.get("postprocess", {"kind": "identity"})),
            "proposal_postprocess": copy.deepcopy(proposal.get("postprocess", {"kind": "identity"})),
            "baseline_search_score": baseline["score"], "proposal_search_score": proposal["score"],
            "eligible_trial_ids": [self.successes[i][0]["trial_id"] for i in sorted(eligible)],
            "excluded_candidates": excluded, "excluded_llm_candidates": excluded,
            "generated_code_policy": "positive_exact_recipe_matched_ablation_then_locked_pool_comparison",
            "independent_confirmation_available": bool(len(self.confirmation_idx)),
            "confirmation_used_for_search": False,
            "selection_contract": "one_measured_atomic_recipe_with_own_exact_secondary_evidence",
            "baseline_scope": "fixed initial anchor; source-neutral paired admission for every challenger"}
        # Persist compositions before reading the reserve. Selection/refit cannot
        # ask the planner, change weights or retry this comparison afterwards.
        atomic_json(self.directory / "locked_supervised_comparison.json", locked)
        self._supervised_confirmation_consumed = True
        if proposal is baseline:
            decision = {"accepted": False, "reason": "no_eligible_primary_improvement"}
        elif not len(self.confirmation_idx):
            # No held-out assurance is claimed here. Require exact positive
            # matched evidence and (for time data) actual earlier rolling
            # windows, then preserve the better locked primary composition.
            plans = {result["trial_id"]: self._secondary_plan(result["action"])
                for result in self.research_results if result.get("tool") in
                {"ablate_feature_code", "validate_recipe_pair", "cross_validate_recipe"}
                and result.get("action") and result.get("trial_id")}
            decision = adaptive_selection_guard(self.records, self.research_results,
                [m["trial_id"] for m in locked["proposal_members"]], baseline["score"], proposal["score"],
                baseline_trial_ids=[m["trial_id"] for m in locked["baseline_members"]],
                task_type=self.task.task_type, metric=self.task.metric,
                task_metadata=self.task.task_metadata, split_info=self.split_info,
                trusted_secondary_plans=plans, **self._admission_context())
        elif any(m["trial_id"] not in self.confirmation_predictions
                for m in locked["baseline_members"] + locked["proposal_members"]):
            decision = {"accepted": False, "reason": "independent_confirmation_predictions_unavailable"}
        else:
            def predict(option):
                values = sum(w * self.confirmation_predictions[r["trial_id"]]
                    for w, (r, _, _) in zip(option["weights"], self.successes) if w > 1e-8)
                return apply_postprocess(values, option.get("postprocess", {"kind": "identity"}))
            decision = supervised_confirmation_decision(self.task.y[self.confirmation_idx],
                predict(proposal), predict(baseline), self.task.metric,
                task_type=self.task.task_type, n_classes=len(self.task.classes),
                units=self.confirmation_units,
                unit_kind=self.split_info["confirmation"]["unit_kind"], seed=self.config.seed,
                temporal_evidence_confirmed=self._temporal_proposal_evidence(proposal, state))
        locked["decision"] = decision
        return (proposal if decision["accepted"] else baseline), locked

    def select(self, final=False):
        if not self.successes:
            return None
        supervised_guard = getattr(self, "_supervised_guard_enabled", False)
        if getattr(self, "_supervised_selection_lock", None):
            previous_count, locked_state = self._supervised_selection_lock
            if previous_count != len(self.successes) or not final:
                raise RuntimeError("Supervised confirmation consumed; further adaptive selection is forbidden")
            return copy.deepcopy(locked_state)
        if getattr(self, "_supervised_confirmation_consumed", False):
            raise RuntimeError("Supervised confirmation consumed before a publication failure")
        if final and self.task.task_type == "ranking" and getattr(self, "_ranking_selection_lock", None):
            previous_count, locked_state = self._ranking_selection_lock
            if previous_count != len(self.successes):
                raise RuntimeError("Ranking confirmation already consumed; further adaptive selection is forbidden")
            return copy.deepcopy(locked_state)
        predictions = [r[1] for r in self.successes]
        selection_guard = None
        if final and supervised_guard:
            selected, selection_guard = self._supervised_final_selection()
        elif final and self.task.task_type == "anomaly_detection":
            baseline = next((i for i, (record, _, _) in enumerate(self.successes)
                             if record.get("origin") == "builtin"
                             and not record["candidate"].get("parent_id")
                             and not record["candidate"].get("feature_code")
                             and record.get("semantic_fingerprint") in self.initial_recipe_keys), None)
            selected = exploratory_anomaly_selection(self.successes, baseline_index=baseline)
            selection_guard = selected["guard"]
        elif self.config.ensemble and final and self.task.task_type not in {"clustering", "anomaly_detection"}:
            # Extra ensembles are evaluated only after search has finished.
            # Keep the original bounded selector, with the available builtin
            # pool as a feasible alternative when LLM trials displace its members.
            indices = sorted(range(len(self.successes)), key=lambda i: -self.successes[i][0]["utility"])[:8]
            counts = np.bincount(self.task.y[self.train_idx].astype(int), minlength=len(self.task.classes)) if self.task.task_type == "classification" else None
            groups = pd.util.hash_pandas_object(self.task.X.iloc[self.valid_idx], index=False).to_numpy() if counts is not None else None
            if self.task.task_type == "ranking":
                groups = self.task.groups[self.valid_idx]
            all_pool = self._ensemble_selection(indices, counts, groups)
            builtin_indices = self._builtin_finalists()
            builtin_pool = (all_pool if builtin_indices == indices else
                            self._ensemble_selection(builtin_indices, counts, groups) if builtin_indices else None)
            diverse_indices = self._diverse_finalists(indices)
            diverse_pool = (all_pool if diverse_indices == indices else
                            self._ensemble_selection(diverse_indices, counts, groups))
            incumbent = self._incumbent_selection()
            sign = -1. if direction(self.task.metric) == "minimize" else 1.
            chosen_pool, selected = "all_origin", all_pool
            for name, option in (("builtin_only", builtin_pool), ("family_diverse", diverse_pool),
                                 ("previous_incumbent", incumbent)):
                if option is not None and sign * option["score"] > sign * selected["score"]:
                    chosen_pool, selected = name, option
            # These fields continue to describe the global single best model.
            selected = {**selected, "single_best_index": all_pool["single_best_index"],
                        "single_best_score": all_pool["single_best_score"]}
            selection_guard = {
                "kind": "final_only_builtin_pool_guard", "chosen_pool": chosen_pool,
                "all_pool_score": all_pool["score"],
                "builtin_pool_score": builtin_pool["score"] if builtin_pool is not None else None,
                "family_diverse_pool_score": diverse_pool["score"],
                "incumbent_score": incumbent["score"] if incumbent is not None else None,
                "gain_vs_all_pool": sign * (selected["score"] - all_pool["score"]),
                "all_pool_trial_ids": [self.successes[i][0]["trial_id"] for i in indices],
                "builtin_pool_trial_ids": [self.successes[i][0]["trial_id"] for i in builtin_indices],
                "family_diverse_pool_trial_ids": [self.successes[i][0]["trial_id"] for i in diverse_indices],
                "builtin_pool_reused_all_pool": builtin_pool is all_pool,
                "builtin_pool_provenance": "all resolved recipe ancestors are builtin; not an independent offline run",
                "scope": "builtin_and_family_diverse_pools_and_materialized_incumbent_at_finalization",
            }
        else:
            permitted = sorted(self._selection_pools()[1]) if supervised_guard else list(range(len(self.successes)))
            if not permitted:
                return None
            best = max(permitted, key=lambda i: self.successes[i][0]["utility"])
            weights = np.zeros(len(predictions)); weights[best] = 1.
            score = self.successes[best][0]["score"]
            selected = {"weights": weights, "prediction": predictions[best], "score": score,
                        "single_best_index": best, "single_best_score": score}
        if final and self.task.task_type == "ranking":
            # Lock the search-selected proposal and clean baseline before opening
            # reserved labels. Exactly one comparison; never tune blends here.
            clean = [i for i, (record, _, _) in enumerate(self.successes)
                     if record.get("origin") == "builtin"
                     and record["candidate"].get("parent_id") is None
                     and not record["candidate"].get("feature_code")
                     and record.get("semantic_fingerprint") in self.initial_recipe_keys]
            baseline = max(clean, key=lambda i: self.successes[i][0]["utility"]) if clean else 0
            baseline_id = self.successes[baseline][0]["trial_id"]
            proposal_ids = [r["trial_id"] for w, (r, _, _) in zip(selected["weights"], self.successes) if w > 1e-8]
            guard = {"kind": "single_reserved_query_confirmation", "baseline_trial_id": baseline_id,
                     "clean_initial_baseline": bool(clean), "proposal_trial_ids": proposal_ids,
                     "proposal_weights_locked_before_labels": selected["weights"].tolist(),
                     "proposal_search_score": selected["score"], "confirmation_used_for_search": False}
            if (clean and len(self.confirmation_idx)
                    and all(k in self.confirmation_predictions for k in [baseline_id] + proposal_ids)):
                proposal = sum(w * self.confirmation_predictions[r["trial_id"]]
                               for w, (r, _, _) in zip(selected["weights"], self.successes) if w > 1e-8)
                guard["decision"] = ranking_confirmation_decision(
                    self.task.y[self.confirmation_idx], proposal, self.confirmation_predictions[baseline_id],
                    self.task.groups[self.confirmation_idx], self.task.metric)
            else:
                guard["decision"] = {"accepted": False, "reason": "independent_confirmation_unavailable"}
            if not guard["decision"]["accepted"]:
                weights = np.zeros(len(self.successes)); weights[baseline] = 1.
                selected = {"weights": weights, "prediction": predictions[baseline],
                            "score": self.successes[baseline][0]["score"], "single_best_index": baseline,
                            "single_best_score": self.successes[baseline][0]["score"]}
            selection_guard = guard
        state = {"weights": selected["weights"], "score": selected["score"],
                 "single_best_score": selected["single_best_score"],
                 "single_best_trial": self.successes[selected["single_best_index"]][0]["trial_id"],
                 "postprocess": selected.get("postprocess", {"kind": "identity"})}
        valid = selected["prediction"]
        if selection_guard is not None:
            state["selection_guard"] = selection_guard
        test = np.zeros_like(self.successes[0][2], dtype=np.float64)
        state["members"] = []
        for weight, (r, _, pred) in zip(state["weights"], self.successes):
            if weight <= 1e-8:
                continue
            test += weight * pred
            state["members"].append({"trial_id": r["trial_id"], "weight": float(weight),
                                      "candidate": r["candidate"], "best_iteration": r.get("best_iteration"),
                                      "trial_seconds": r["elapsed_seconds"]})
        test = apply_postprocess(test, state["postprocess"])
        if final and supervised_guard:
            self._supervised_selection_lock = (len(self.successes), copy.deepcopy(state))
        self._write(test, "selected_validation_models", state["score"], members=state["members"])
        np.savez_compressed(self.directory / "selected_predictions.npz", valid_pred=valid, test_pred=test,
                            valid_idx=self.valid_idx)
        # y_valid is deliberately kept outside every generated-code input.
        atomic_json(self.directory / "selection.json", state)
        self.best_state = state
        if final and self.task.task_type == "ranking":
            self._ranking_selection_lock = (len(self.successes), copy.deepcopy(state))
        if final and supervised_guard:
            self._supervised_selection_lock = (len(self.successes), copy.deepcopy(state))
        return state

    def reserve(self):
        if not self.config.refit:
            return min(15., self.config.seconds * .1)
        baseline = min(300., max(20., self.config.seconds * .22))
        # Use each measured fit's actual row count (ranking, for example, keeps
        # confirmation rows outside its training subset). Estimates are not a
        # guarantee, but must not silently assume that inner and full fits cost
        # the same. The fixed margin also covers worker and prediction overhead.
        costs = {}
        for index, (record, _, _) in enumerate(self.successes):
            rows = record.get("actual_training_rows") or len(self.train_idx)
            factor = max(1.8, len(self.task.X) / max(1, rows) * 1.25)
            costs[record.get("trial_id", str(index))] = max(5., record.get("elapsed_seconds", 0.)) * factor
        self._refit_cost_estimates = costs
        if (getattr(self, "_incremental_selection_enabled", False)
                and getattr(self, "_supervised_guard_enabled", False) and self.successes):
            pure, eligible = self._selection_pools()
            compositions = []
            for key, indices in (("builtin", pure), ("eligible", eligible)):
                if not indices:
                    continue
                best = max(indices, key=lambda i: self.successes[i][0]["utility"])
                members = [self.successes[best][0]["trial_id"]]
                compositions.append(members)
            if self.best_state:
                compositions.append([m["trial_id"] for m in self.best_state["members"]])
            self._refit_reservation_pool = sorted({trial for members in compositions for trial in members})
            measured = max((sum(costs[trial] for trial in members) for members in compositions), default=0.)
            self._refit_reservation_compositions = compositions
            # Reserve for real attainable compositions, rather than the three
            # most expensive members from unrelated pools. Final alternatives
            # must pass _selection_affordable before the sealed comparison.
            return max(20., measured + 15., getattr(self, "_automatic_recipe_refit_reserve", 0.))
        if self.best_state:
            ranking = sorted(range(len(self.successes)), key=lambda i: -self.successes[i][0]["utility"])
            eligible = set(ranking[:1])
            if self.config.ensemble:
                # Match every pool select(final=True) can choose: all-origin,
                # builtin-only, family-diverse and the materialized incumbent.
                eligible.update(ranking[:8])
                eligible.update(self._builtin_finalists())
                families = set()
                for i in ranking:
                    family = self.successes[i][0].get("candidate", {}).get("family", "unknown")
                    if family not in families:
                        eligible.add(i)
                        families.add(family)
            if getattr(self, "_supervised_guard_enabled", False):
                # A better unconfirmed LLM trial must not hide the pure
                # or independently confirmed member of the same family.
                pure = [i for i in ranking if recipe_lineage(self.successes[i][0], self.records)["pure_builtin"]]
                permitted = list(pure)
                if getattr(self, "research_results", []):
                    try:
                        decisions = build_decision_state(self.records, self.research_results,
                            task_type=self.task.task_type, metric=self.task.metric,
                            task_metadata=self.task.task_metadata, **self._admission_context())
                        permitted += [i for i in ranking if i not in permitted and
                            candidate_decision(self.successes[i][0]["candidate"], decisions)["eligible_for_final_comparison"]
                            and self._ensemble_members_eligible(self.successes[i][0]["candidate"], decisions)]
                    except (KeyError, ValueError, TypeError, OverflowError):
                        pass
                for pool in (pure, sorted(permitted, key=lambda i: -self.successes[i][0]["utility"])):
                    eligible.update(pool[:8 if self.config.ensemble else 1])
                    if not self.config.ensemble:
                        continue
                    families = set()
                    for i in pool:
                        family = self.successes[i][0]["candidate"]["family"]
                        if family not in families:
                            eligible.add(i); families.add(family)
            by_id = {r.get("trial_id"): i for i, (r, _, _) in enumerate(self.successes)}
            eligible.update(by_id[m["trial_id"]] for m in self.best_state["members"]
                            if m.get("trial_id") is not None and m["trial_id"] in by_id)
            estimates = sorted((costs[self.successes[i][0].get("trial_id", str(i))]
                                for i in eligible), reverse=True)
            count = self.config.max_models if self.config.ensemble else 1
            measured = sum(estimates[:count])
            # Older in-memory callers may provide only the incumbent timing.
            if not measured:
                ratio = len(self.task.X) / max(1, len(self.train_idx))
                measured = sum(m["trial_seconds"] for m in self.best_state["members"]) * max(1.8, ratio * 1.25)
            self._refit_reservation_pool = [self.successes[i][0].get("trial_id", str(i)) for i in sorted(eligible)]
            # Capping this at a budget fraction hid an unaffordable final blend.
            # Stop search when the measured cost requires it; finalize can still
            # choose an affordable smaller selection if estimates exceed time left.
            baseline = max(baseline, measured + 15.)
        return max(baseline, getattr(self, "_automatic_recipe_refit_reserve", 0.))

    def _pending_final_recipe_checks(self):
        if not getattr(self, "_supervised_guard_enabled", False) or not self.successes:
            return []
        context = self._admission_context()
        state = self._cached_decision_state()
        anchor = next((r for r in self.records if r["trial_id"] == context["anchor_trial_id"]), None)
        if anchor is None:
            return []
        queue = []
        for record in sorted((r for r, _, _ in self.successes), key=lambda r: -r["utility"]):
            # A weaker singleton need not consume publication-validation time.
            # Its predictions remain available to an explicit whole-blend recipe.
            if (record["trial_id"] == context["anchor_trial_id"]
                    or record["utility"] <= anchor["utility"] + 1e-12):
                continue
            receipt = candidate_decision(record["candidate"], state) if state else {}
            if receipt.get("eligible_for_final_comparison") or receipt.get("state") in {"rejected", "invalid"}:
                continue
            required = ["validate_recipe_pair"] + (["ablate_feature_code"] if record["candidate"].get("feature_code") else [])
            if any(not self._recipe_check_attempted(record["trial_id"], tool, context["anchor_trial_id"])
                   for tool in required):
                queue.append(record)
        return queue

    def _recipe_check_attempted(self, trial_id, tool, anchor_id):
        return any(r.get("tool") == tool and r.get("action", {}).get("trial_id") == trial_id
            and "folds" not in r.get("action", {}) and (tool == "ablate_feature_code"
                or r.get("action", {}).get("baseline_trial_id") == anchor_id)
            for r in self.research_results)

    def _recipe_check_budget(self, record):
        """Estimate one exact contender's remaining checks without double fits."""
        anchor_id = self._admission_context()["anchor_trial_id"]
        anchor = next(r for r in self.records if r["trial_id"] == anchor_id)
        folds, _ = self._secondary_plan()
        tools = ["validate_recipe_pair"] + (["ablate_feature_code"] if record["candidate"].get("feature_code") else [])
        seen, work, dispatch, blocked, cached = set(), 0., 0., 0, 0
        for tool in tools:
            if self._recipe_check_attempted(record["trial_id"], tool, anchor_id):
                continue
            baseline = anchor
            if tool == "ablate_feature_code":
                baseline = copy.deepcopy(record)
                baseline["candidate"].pop("feature_code", None)
                baseline["candidate"].pop("feature_code_sha256", None)
                baseline["candidate"].pop("feature_request", None)
            plan = plan_secondary_fits(self, record, baseline, folds)
            blocked += plan["blocked_terminal_fits"]
            cached += plan["cached_fits"]
            for entry in plan["entries"]:
                key = entry["execution_identity_sha256"]
                if entry["cached_fit"] is not None or entry["terminal_attempt"] is not None or key in seen:
                    continue
                seen.add(key)
                dispatch = max(dispatch, work + entry["time_cap_seconds"])
                work += entry["estimated_seconds"]
        return {"trial_id": record["trial_id"], "estimated_seconds": work,
            "dispatch_seconds": max(work, dispatch), "required_new_fits": len(seen),
            "blocked_terminal_fits": blocked, "cached_fits": cached}

    def _review_wall_reserve(self):
        planner = getattr(self, "planner", None)
        if planner is None or not hasattr(planner, "_can_call") or not planner._review_call_reserve():
            return 0.
        reason = planner._call_block_reason("review") if hasattr(planner, "_call_block_reason") else None
        recovery = planner.recovery_status("review") if hasattr(planner, "recovery_status") else {}
        temporary = recovery.get("next_retry_seconds", 0.) > 0.
        if not planner._can_call("review") and not (temporary and reason in {"provider_cooldown", "role_schema_cooldown"}):
            return 0.
        return min(180., self.config.seconds * .08)

    def _search_reserve(self):
        # Reserve for one attainable next challenger, not every unconfirmed
        # recipe ever observed. Completed fits are reused by execution identity.
        base = self.reserve() + self._review_wall_reserve()
        self._next_admission_budget = None
        if not getattr(self, "_supervised_guard_enabled", False):
            return base
        available = self.remaining() - base - 15.
        slots = self.max_secondary_fits - self.secondary_fits_attempted
        blend_reserve = base
        blend = self._automatic_blend_plan()
        if blend is not None:
            check = blend["secondary_budget"]
            needed = (max(self.reserve(), blend["refit_reserve_seconds"])
                + self._review_wall_reserve() + blend["additional_dispatch_seconds"])
            if not check["blocked_terminal_fits"] and check["required_new_fits"] <= slots and needed < self.remaining():
                blend_reserve = max(base, needed)
        for record in self._pending_final_recipe_checks()[:8]:
            plan = self._recipe_check_budget(record)
            needed = plan["dispatch_seconds"] + max(5., .10 * plan["estimated_seconds"])
            if (not plan["blocked_terminal_fits"] and plan["required_new_fits"] <= slots
                    and needed <= available):
                self._next_admission_budget = plan
                return max(blend_reserve, base + needed + 15.)
        return blend_reserve

    def _followup_fit_reserve(self, candidate=None):
        estimator = getattr(self.graph, "expected_cost", None)
        if candidate is not None and estimator is not None:
            expected_fit = estimator(candidate)
        else:
            parents = self.graph.ranked()[:3]
            expected_fit = min((estimator(row["candidate"]) if estimator is not None
                                else float(row.get("elapsed_seconds", 35.))
                                for row in parents), default=35.)
        return max(10., min(180., 1.15 * expected_fit))

    def _cycle_timing(self, candidate=None):
        """Conservative measured allowances, charged against the run deadline.

        Estimates admit an experiment, not a claim that it will finish. Every
        worker still gets a hard timeout and unused reservation is released.
        The candidate's family is used when known; otherwise cover the slower
        measured parent rather than assuming that every future fit is cheap.
        """
        planner = self.planner
        calls = getattr(planner, "calls", 0)
        mean_api = getattr(planner, "wall_seconds", 0.) / max(1, calls)
        api_cap = min(180., max(30., self.config.seconds * .2))
        # Feedback can be much slower than the initial hypothesis/coder. A
        # cheap first response must not collapse its later analysis allowance.
        api_seconds = min(api_cap, max(120., 1.5 * mean_api)) if calls else api_cap
        records = getattr(self, "records", [])
        successful = [r for r in records if r.get("status") == "ok"]
        family = (candidate or {}).get("family")
        if family:
            measured = [r for r in successful if r.get("candidate", {}).get("family") == family][-8:]
        else:
            measured = list(self.graph.ranked()[:3]) + successful[-5:]
        costs = [float(r.get("elapsed_seconds", 0.)) for r in measured]
        costs = [v for v in costs if math.isfinite(v) and v > 0]
        expected = max(costs, default=35.)
        if candidate is not None and hasattr(self.graph, "expected_cost"):
            predicted = float(self.graph.expected_cost(candidate))
            if math.isfinite(predicted) and predicted > 0:
                expected = max(expected, predicted)
        fit = min(self.config.trial_seconds, max(10., 1.5 * expected + 3.))
        return {"api_seconds": api_seconds, "primary_seconds": fit,
                "secondary_fit_seconds": fit}

    def _search_storage_available(self):
        """Bound retained prediction arrays when the count guard is large.

        This is an admission estimate for parent-process storage, independent
        of the existing per-worker RSS enforcement. It is not an OS-wide cap.
        """
        if getattr(self.config, "budget_mode", "count") != "time":
            return True
        arrays = [a for _, valid, test in self.successes for a in (valid, test)]
        arrays += list(getattr(self, "confirmation_predictions", {}).values())
        sizes = [int(getattr(a, "nbytes", 0)) for a in arrays]
        used = sum(sizes)
        next_estimate = 3 * max(sizes, default=0)
        limit = self.config.memory_mb * 1024 ** 2 * .20
        self._search_storage_budget = {"retained_prediction_bytes": used,
            "next_prediction_bytes_estimate": next_estimate,
            "limit_bytes": int(limit), "scope": "parent_retained_prediction_arrays_not_total_process_RSS"}
        return used + next_estimate < limit

    def _llm_allowance(self, candidate=None, maximum=180.):
        # The completion call, including all retries, must leave the current
        # refit reserve and enough time for an actual follow-up model trial.
        fit_reserve = self._followup_fit_reserve(candidate)
        return max(0., min(maximum, self.remaining() - self._search_reserve() - fit_reserve - 8.))

    def _release_unaffordable_coding_phase(self):
        if (not self.config.llm_features or self._coding_phase_attempted
                or getattr(self, "_coding_phase_budget_released", False)):
            return
        status = self.planner.budget_status() if hasattr(self.planner, "budget_status") else None
        feasible = (status["can_start_codegen"] if status is not None else
                    self.planner.max_calls - self.planner.calls >= 2)
        if not feasible:
            self._coding_phase_budget_released = True
            self._coding_phase_outcome = "insufficient_hypothesis_and_coder_budget"
            self.journal.emit("coding_phase_skipped", reason=self._coding_phase_outcome)

    @contextmanager
    def _preserve_llm_calls(self, reserved):
        """Apply the reservation to retries as well as the first HTTP request."""
        if hasattr(self.planner, "_extra_reserved_calls"):
            previous = self.planner._extra_reserved_calls
            self.planner._extra_reserved_calls += reserved
            try:
                yield
            finally:
                self.planner._extra_reserved_calls = previous
            return
        total_limit = self.planner.max_calls
        self.planner.max_calls = max(self.planner.calls, total_limit - reserved)
        try:
            yield
        finally:
            self.planner.max_calls = total_limit

    def _inspection_frames(self, record=None):
        """Reproduce input features without fitting a prediction model."""
        recipe = record["candidate"] if record else {}
        frames = self._frames(recipe, allowance=min(30., max(0., self._llm_allowance() - 10.)))
        frames = [frames[0], frames[1], frames[-1]]
        metadata = {"representation": "raw_features_after_recorded_row_code",
                    "model_training_performed": False, "transformer_fitted": False}
        configured = (recipe.get("features") or {}).get("fitted_transforms")
        if configured:
            from frankenml_fitted_transforms import FittedTransforms
            features = recipe.get("features") or {}
            selected, dropped = features.get("selected_columns"), set(features.get("drop_columns", []))
            allowed = [c for c in frames[0] if c not in dropped and (selected is None or c in selected)]
            transformer = FittedTransforms(configured).fit(frames[0].loc[:, allowed])
            frames = [transformer.transform(frame.loc[:, allowed]) for frame in frames]
            metadata.update(representation="raw_features_after_row_code_and_explicit_fitted_transforms",
                transformer_fitted=True, fitted_on="primary_training_features_only",
                fitted_transform_metadata=transformer.metadata())
        return frames, metadata

    def _ensemble_members_eligible(self, candidate, state=None):
        """Require valid frozen components; evaluate quality on the whole recipe."""
        if candidate.get("family") != "llm_ensemble":
            return True
        from frankenml_ensemble_tools import ensemble_component_admission
        state = self._cached_decision_state() if state is None else state
        receipt = ensemble_component_admission(candidate, self.records, self.task.task_type, state)
        if not receipt["eligible"]:
            return False
        # The primary engine cache proves that the component actually produced
        # usable predictions. Neither a historical score nor a recipe alone is
        # sufficient. Do not score, optimize or inspect confirmation labels here.
        try:
            cached = {}
            for row, valid, test in self.successes:
                identity = row["trial_id"]
                if identity in cached:
                    return False
                cached[identity] = (row, valid, test)
            test_shape = None
            for member in candidate["ensemble"]["members"]:
                row, valid, test = cached[member["trial_id"]]
                if row.get("split_hash") != receipt["primary_split_hash"] or valid is None or test is None:
                    return False
                valid, test = np.asarray(valid), np.asarray(test)
                if self.task.task_type == "classification" and (valid.ndim != 2 or test.ndim != 2):
                    return False
                validate_predictions(valid, len(self.y_valid), self.task.task_type, len(self.task.classes))
                rows = len(self.task.X_test) if hasattr(self.task, "X_test") else len(test)
                validate_predictions(test, rows, self.task.task_type, len(self.task.classes))
                if test_shape is not None and test.shape != test_shape:
                    return False
                test_shape = test.shape
            return True
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
            return False

    def _validate_ensemble_candidate(self, candidate):
        from frankenml_ensemble_tools import verify_ensemble_candidate
        checked = verify_ensemble_candidate(candidate, self.records, self.task.task_type)
        if not self._ensemble_members_eligible(checked):
            raise ValueError("Ensemble components require valid execution, exact ancestry, aligned splits and cached predictions")
        if not self.config.llm_features and any(m["recipe"].get("feature_code")
                for m in checked["ensemble"]["members"]):
            raise ValueError("Generated ensemble member features are disabled")
        self._preflight_ensemble_oof(checked)
        return checked

    def _preflight_ensemble_oof(self, candidate):
        """Reject an impossible required training plan before any base fit."""
        if not requires_oof(candidate):
            return []
        time_column = (self.split_info.get("details") or {}).get("column") if str(
            self.split_info.get("kind", "")).startswith("temporal") else None
        key = self.graph.semantic_fingerprint(candidate)
        cache = getattr(self, "_oof_admission_cache", None)
        if cache is None:
            self._oof_admission_cache = cache = {}
        if key in cache:
            result = copy.deepcopy(cache[key])
            if isinstance(result, dict):
                raise AdmissionRejected(result)
            return result
        folds, _ = self._secondary_plan()
        parts = [("primary_training", self.train_idx), *[("required_secondary_" + str(index),
            fold["train_idx"]) for index, fold in enumerate(folds)]]
        reports = []
        try:
            for scope, indices in parts:
                reports.append(exact_oof_admission(candidate, self.task.X.iloc[indices],
                    self.task.y[indices], task_type=self.task.task_type, seed=self.config.seed,
                    groups=self.task.groups[indices] if self.task.groups is not None else None,
                    time_column=time_column, scope=scope))
        except AdmissionRejected as exc:
            cache[key] = copy.deepcopy(exc.evidence)
            raise
        cache[key] = copy.deepcopy(reports)
        return reports

    def _ensemble_refit_reserve(self, candidate):
        if candidate.get("family") != "llm_ensemble" or not self.config.refit:
            return 0.
        cost = float(self.graph.expected_cost(candidate))
        ratio = len(self.task.X) / max(1, len(self.train_idx))
        return 1.5 * cost * max(1., ratio) + 10.

    def _compile_ensemble_action(self, proposed):
        """Resolve an LLM proposal into a locked recipe, never a quality claim."""
        from frankenml_ensemble_tools import resolve_ensemble_candidate
        result = {"trial_id": f"research_{len(self.research_results):03d}",
            "tool": proposed.get("tool"), "status": "unavailable", "score": None,
            "utility": None, "new_training_performed": False,
            "scope": "proposal compilation only; no measured ensemble improvement",
            "evidence_audit": proposed.get("evidence_audit"), "initiator": "llm"}
        try:
            action = validate_research_action(proposed, self.records, task_type=self.task.task_type)
            result["action"] = {k: v for k, v in action.items() if k != "evidence_audit"}
            candidate = resolve_ensemble_candidate(action, self.records, self.task.task_type,
                evidence_audit=proposed.get("evidence_audit"))
            self._validate_ensemble_candidate(candidate)
            expected = float(self.graph.expected_cost(candidate))
            if not math.isfinite(expected) or expected <= 0 or expected > self.config.trial_seconds:
                raise ValueError("Estimated complete ensemble exceeds the per-trial wall-time allowance")
            if self.remaining() <= self._ensemble_refit_reserve(candidate) + expected + self._review_wall_reserve() + 8.:
                raise ValueError("Insufficient time for the complete ensemble and its full refit reserve")
            result.update(status="compiled", ensemble_proposal={"method": candidate["ensemble"]["method"],
                "member_ids": [m["trial_id"] for m in candidate["ensemble"]["members"]],
                "expected_primary_seconds": expected, "requires_primary_and_secondary_validation": True,
                "publication_authorized": False})
            return candidate
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            if isinstance(exc, AdmissionRejected):
                result["admission"] = exc.evidence
            result["error"] = str(exc)[:600]
            return None
        finally:
            self.research_results.append(result)
            atomic_json(self.directory / "research_results.json", self.research_results)
            self.journal.emit("ensemble_action_compiled", result=result)

    def _compile_family_transfer_action(self, proposed):
        """Transfer a measured representation, then use ordinary candidate checks."""
        from frankenml_transfer_tools import resolve_family_transfer_candidate
        from frankenml_llm import preflight_candidate_columns
        result = {"trial_id": f"research_{len(self.research_results):03d}",
            "tool": "propose_family_transfer", "status": "unavailable", "score": None,
            "utility": None, "new_training_performed": False,
            "scope": "proposal compilation only; no measured transfer improvement",
            "evidence_audit": proposed.get("evidence_audit"), "initiator": "llm"}
        try:
            if getattr(self, "_supervised_confirmation_consumed", False):
                raise ValueError("Research is closed after final confirmation")
            action = validate_research_action(proposed, self.records, task_type=self.task.task_type)
            result["action"] = {k: v for k, v in action.items() if k != "evidence_audit"}
            candidate = resolve_family_transfer_candidate(action, self.records, self.task.task_type,
                evidence_audit=proposed.get("evidence_audit"))
            normalized = self.graph.normalize_candidate(candidate)
            for key in ("features", "cleaning", "target_transform", "class_weight_power", "max_class_weight",
                        "feature_code", "feature_code_sha256"):
                if normalized.get(key) != candidate.get(key):
                    raise ValueError("Queue normalization would change the transferred representation: " + key)
            if not self.config.llm_features and candidate.get("feature_code"):
                raise ValueError("Generated features are disabled")
            candidate["column_validation"] = preflight_candidate_columns(candidate, self.task.profile)
            candidate["effective_config"] = effective_config(candidate, task_type=self.task.task_type,
                metric=self.task.metric, task_metadata=self.task.task_metadata)
            expected = float(self.graph.expected_cost(candidate))
            if not math.isfinite(expected) or expected <= 0 or expected > self.config.trial_seconds:
                raise ValueError("Estimated transferred recipe exceeds the per-trial allowance")
            if self.remaining() <= self._search_reserve() + expected + 8.:
                raise ValueError("Insufficient time for transfer and protected validation/refit work")
            result.update(status="compiled", transfer_proposal={
                "source_trial_id": action["source_trial_id"], "family": candidate["family"],
                "expected_primary_seconds": expected, "requires_primary_and_secondary_validation": True,
                "publication_authorized": False})
            return candidate
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            result["error"] = str(exc)[:600]
            return None
        finally:
            self.research_results.append(result)
            atomic_json(self.directory / "research_results.json", self.research_results)
            self.journal.emit("family_transfer_action_compiled", result=result)

    def _research_action(self, proposed, *, automatic=False, followup=False):
        """Execute a bounded trusted tool; its fits never enter the ensemble."""
        if getattr(self, "_supervised_confirmation_consumed", False) or getattr(self, "_ranking_selection_lock", None):
            raise RuntimeError("Research is closed after final confirmation")
        action = validate_research_action(proposed, self.records, task_type=self.task.task_type)
        feedback_required = not automatic
        feedback_allowance = self._llm_allowance() if feedback_required else 0.
        if feedback_required and feedback_allowance < 20.:
            # The requesting completion may have spent its whole allowance.
            # This applies to cheap inspections and cached results as well as
            # secondary fits: do not claim a usable tool iteration without a
            # normal follow-up call, independently of final review.
            self.journal.emit("research_action_skipped", tool=action["tool"],
                              reason="ordinary_feedback_wall_budget",
                              feedback_allowance_seconds=feedback_allowance)
            return False
        identity = {k: v for k, v in action.items() if k not in {"reason", "evidence_claims"}}
        cache_key = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        if cache_key in self.research_cache:
            cached = self.research_cache[cache_key]
            self.journal.emit("research_action_cached", action=identity,
                              result_id=cached["trial_id"])
            if any(r.get("trial_id") == cached["trial_id"] or r.get("cached_from") == cached["trial_id"]
                   for r in self.research_results[-2:]):
                return False
            replay = copy.deepcopy(cached)
            replay.update(trial_id=f"research_{len(self.research_results):03d}", cached_from=cached["trial_id"],
                          elapsed_seconds=0., new_training_performed=False)
            if "actual_model_fits" in replay:
                replay["origin_actual_model_fits"] = replay["actual_model_fits"]
                replay["actual_model_fits"] = 0
                replay["reused_model_fits"] = sum(row.get("status") == "ok"
                    for rows in replay.get("evaluations", {}).values() for row in rows)
                replay["evaluations_describe_cached_source_action"] = True
            self.research_results.append(replay)
            atomic_json(self.directory / "research_results.json", self.research_results)
            return True
        result = {"trial_id": f"research_{len(self.research_results):03d}",
                  "tool": action["tool"], "action": identity, "status": "unavailable",
                  "score": None, "utility": None,
                  "scope": "adaptive diagnostic on supplied training data; never outer/test labels",
                  "evidence_audit": proposed.get("evidence_audit"), "reason": action.get("reason"),
                  "acceptance_criterion": action.get("acceptance_criterion")}
        result["initiator"] = ("automatic_midsearch_check" if followup else "automatic_finalist_check") if automatic else "llm"
        started = time.monotonic()
        indexed = {r["trial_id"]: r for r in self.records}
        try:
            current = indexed.get(action.get("trial_id"))
            if action["tool"] == "inspect_ensemble":
                from frankenml_ensemble_tools import inspect_ensemble_predictions
                inspection = inspect_ensemble_predictions(action, self.successes, self.y_valid,
                    self.task.task_type, self.task.metric)
                result.update(status="ok", ensemble_inspection=inspection,
                    new_training_performed=False, model_training_performed=False)
            elif action["tool"] == "inspect_trial":
                result.update(status="ok", experiment=compact_experiment(current),
                              score=current.get("score"), utility=current.get("utility"),
                              retrieved_trial_id=current["trial_id"], new_training_performed=False)
                if os.environ.get("FRANKEN_LLM_TOOLKIT", "1") != "0":
                    result["generated_code"] = inspect_generated_code(current,
                        start_line=action.get("code_start_line", 1), start_column=action.get("code_start_column", 0))
                parent = indexed.get(current["candidate"].get("parent_id"))
                if parent:
                    result["parent"] = compact_experiment(parent)
            elif action["tool"] in {"inspect_data", "inspect_errors"}:
                frames, representation = self._inspection_frames(current)
                columns = action["columns"]
                if any(c not in frame for frame in frames for c in columns):
                    raise ValueError("Requested feature is absent from the chosen representation")
                if action["tool"] == "inspect_data":
                    inspection = inspect_distributions(*frames, columns,
                        text_columns=self.task.task_metadata.get("text_columns", []), seed=self.config.seed)
                else:
                    if self.task.task_type not in {"classification", "regression"}:
                        raise ValueError("Supervised error slices require regression or classification")
                    matched = next((item for item in self.successes if item[0]["trial_id"] == current["trial_id"]), None)
                    if matched is None:
                        raise ValueError("The requested trial's aligned validation predictions are unavailable")
                    inspection = feature_error_slices(frames[0].loc[:, columns], frames[1].loc[:, columns],
                        self.y_valid, matched[1], task_type=self.task.task_type, metric=self.task.metric,
                        text_columns=self.task.task_metadata.get("text_columns", []),
                        max_columns=len(columns), max_slices=8)
                    inspection.update(kind="error_inspection", requested_columns=columns,
                        labels_used="primary_inner_validation_only", independent_confirmation=False)
                result.update(status="ok", inspection=inspection, representation=representation,
                    retrieved_trial_id=current["trial_id"] if current else None,
                    new_training_performed=False, model_training_performed=False)
            else:
                if self.task.task_type not in {"regression", "classification"}:
                    raise ValueError("Secondary validation is available for supervised tabular tasks only")
                if action["tool"] == "ablate_feature_code":
                    recipe = copy.deepcopy(current["candidate"])
                    for key in ("feature_code", "feature_code_sha256", "feature_request"):
                        recipe.pop(key, None)
                    baseline = {"trial_id": result["trial_id"] + "_without_code", "candidate": recipe,
                                "elapsed_seconds": current.get("elapsed_seconds", 0)}
                    result.update(baseline_record_id=baseline["trial_id"],
                        baseline_source_kind="generated_code_removed_from_locked_candidate",
                        candidate_record_sha256=evidence_sha256(current), baseline_record_sha256=evidence_sha256(baseline),
                        baseline_recipe=recipe, candidate_recipe=current["candidate"],
                        ablation_scope="entire generated feature program; all model and structured-feature settings locked")
                    before, after = effective_config(current["candidate"]), effective_config(recipe)
                    without_code = {k: v for k, v in before.items() if k != "feature_code_sha256"}
                    if without_code != after:
                        raise ValueError("Generated-code ablation altered another effective recipe component")
                else:
                    baseline = indexed[action["baseline_trial_id"]]
                folds, metadata = secondary_splits(self.task.X, self.task.y, self.task.task_type,
                    self.train_idx, self.valid_idx, self.split_info, self.config.seed,
                    max_folds=action.get("folds", 2), groups=self.task.groups, cv="folds" in action)
                result["validation_plan"] = metadata
                evaluations = {"candidate": [], "baseline": []}
                feedback_reserve = min(180., max(20., self.config.seconds * .08)) if feedback_required else 0.
                followup_fit_reserve = self._followup_fit_reserve() if feedback_required else 0.
                protected_final = self.reserve() + self._review_wall_reserve()
                protected = protected_final + feedback_reserve + followup_fit_reserve
                available_for_check = self.remaining() - protected - 10.
                execution_plan = plan_secondary_fits(self, current, baseline, folds)
                # Execute each pre-frozen recipe ceiling. Neither remaining
                # wall time nor comparator outcomes may shrink its cache key.
                dispatch_needed = execution_plan["dispatch_seconds"]
                slack = max(2., .10 * execution_plan["required_seconds"])
                budget = min(available_for_check, dispatch_needed + slack)
                result["wall_reservations"] = {
                    "feedback_seconds": feedback_reserve,
                    "followup_fit_seconds": followup_fit_reserve,
                    "refit_and_review_seconds": protected_final,
                    "tool_budget_seconds": max(0., budget),
                    "estimated_new_fit_seconds": execution_plan["required_seconds"],
                    "complete_action_dispatch_seconds": dispatch_needed,
                    "required_new_fits": execution_plan["required_new_fits"],
                    "configured_per_fit_ceiling_seconds": float(self.config.trial_seconds),
                    "per_fit_caps_seconds": execution_plan.get("per_fit_caps_seconds"),
                    "cap_policy": execution_plan.get("cap_policy"),
                    "planned_cached_fits": execution_plan["cached_fits"]}
                remaining_slots = (getattr(self, "max_secondary_fits", 8)
                    - getattr(self, "secondary_fits_attempted", 0))
                if not folds:
                    result["reason"] = "No eligible secondary training-only split"
                elif execution_plan["blocked_terminal_fits"]:
                    result["reason"] = "Exact secondary execution previously failed or was capacity-limited; no automatic retry"
                    result["blocked_terminal_fits"] = execution_plan["blocked_terminal_fits"]
                elif remaining_slots < execution_plan["required_new_fits"]:
                    result["reason"] = "Insufficient fit slots for the complete paired action; no partial comparison started"
                elif budget < dispatch_needed + 2.:
                    result["reason"] = "Insufficient wall budget for complete canonical paired execution while preserving feedback, follow-up and finalization"
                else:
                    tool_deadline = time.monotonic() + budget
                    result["per_fit_time_caps_seconds"] = execution_plan.get("per_fit_caps_seconds")
                    # The paired plan freezes one actual execution ceiling for
                    # both sides and all folds. Preserve the scalar audit field.
                    result["per_fit_time_cap_seconds"] = float(execution_plan["entries"][0]["time_cap_seconds"])
                    fit_records = []
                    actual_fits = 0
                    for entry in execution_plan["entries"]:
                        per_fit_cap = float(entry["time_cap_seconds"])
                        fold, side = entry["fold"], entry["side"]
                        record, fold_index = entry["record"], entry["fold_index"]
                        key = entry["execution_identity_sha256"]
                        cached_fit = cached_secondary_fit(self, key)
                        terminal = getattr(self, "_secondary_terminal_attempts", {}).get(key)
                        fit_id = f"{result['trial_id']}_f{fold_index}_{side}"
                        available = min(tool_deadline - time.monotonic(),
                            self.remaining() - protected_final - feedback_reserve - followup_fit_reserve - 5.)
                        if cached_fit is not None:
                            item = copy.deepcopy(cached_fit)
                            fit_id = item["trial_id"]
                        elif terminal is not None:
                            item = copy.deepcopy(terminal)
                            fit_id = item["trial_id"]
                        elif available < per_fit_cap:
                            item = {"status": "unavailable", "score": None,
                                "reason": "canonical_fit_ceiling_no_longer_available"}
                            result["budget_stopped_before_fold"] = fold["fold_id"]
                        else:
                            self.secondary_fits_attempted = getattr(self, "secondary_fits_attempted", 0) + 1
                            item, _, _ = self.run_trial(copy.deepcopy(record["candidate"]),
                                fit_id, per_fit_cap, evaluation=fold)
                            actual_fits += 1
                            item.setdefault("trial_id", fit_id)
                            fit_records.append(copy.deepcopy(item))
                            item = remember_secondary_fit(self, entry, item)
                        complete = completed_secondary_fit(item)
                        evaluations[side].append({"fold_id": fold["fold_id"], "fit_trial_id": fit_id,
                            "split_hash": fold["split_hash"],
                            "status": item["status"] if complete or item["status"] != "ok" else "capacity_limited",
                            "metric": self.task.metric, "score": item.get("score"),
                            "worker_isolation": copy.deepcopy(item.get("worker_isolation")),
                            "feature_isolation": copy.deepcopy(item.get("feature_isolation")),
                            "temporal_history_diagnostics": copy.deepcopy(
                                (item.get("metadata") or {}).get("temporal_history", {}).get("validation_diagnostics")),
                            "time_cap_seconds": per_fit_cap, "cached_fit": cached_fit is not None,
                            "cap_evidence": copy.deepcopy(entry.get("cap_evidence")),
                            "terminal_attempt_reused": terminal is not None,
                            "source_record_sha256": item.get("secondary_source_record_sha256"),
                            "completion_evidence": {"complete": complete,
                                "cooperative_deadline_reached": (item.get("metadata") or {}).get("cooperative_deadline_reached"),
                                "tabm_stop_reason": ((item.get("metadata") or {}).get("tabm") or {}).get("stop_reason")},
                            "execution_identity": copy.deepcopy(entry["execution_identity"]),
                            "execution_identity_sha256": key})
                    for fold_index, fold in enumerate(folds):
                        for side in ("candidate", "baseline"):
                            if not any(row["fold_id"] == fold["fold_id"] for row in evaluations[side]):
                                evaluations[side].append({"fold_id": fold["fold_id"],
                                    "fit_trial_id": f"{result['trial_id']}_f{fold_index}_{side}",
                                    "split_hash": fold["split_hash"], "status": "unavailable", "score": None,
                                    "metric": self.task.metric, "time_cap_seconds": next(
                                        e["time_cap_seconds"] for e in execution_plan["entries"]
                                        if e["fold_index"] == fold_index and e["side"] == side),
                                    "cached_fit": False, "reason": "planned_fold_not_executed_within_budget"})
                    result["evaluations"] = evaluations
                    result.update(new_training_performed=bool(actual_fits), actual_model_fits=actual_fits,
                        reused_model_fits=sum(row["cached_fit"] for rows in evaluations.values() for row in rows))
                    summary = summarize_paired_folds(evaluations["candidate"], evaluations["baseline"],
                                                     validation_plan=metadata)
                    result["diagnostics"] = {"validation_audit": summary}
                    result["status"] = "ok" if summary.get("paired_folds", 0) else "unavailable"
                    atomic_json(self.directory / "research_fits" / (result["trial_id"] + ".json"), fit_records)
        except Exception as exc:
            result.update(status="error", error=f"{type(exc).__name__}: {exc}"[:1000])
        result["elapsed_seconds"] = time.monotonic() - started
        self.research_results.append(result)
        self.research_cache[cache_key] = result
        atomic_json(self.directory / "research_results.json", self.research_results)
        self.journal.emit("research_action_complete", result=result)
        return True

    def _baseline_ready(self):
        """Give planning measured portfolio coverage before spending API calls."""
        initial = getattr(self, "initial_recipe_keys", set())
        needed = (3 if getattr(self.config, "budget_mode", "count") == "time" else
                  min(len(initial), max(3, self.config.max_trials // 3)) if initial else 3)
        if len(self.records) < 3:
            return False
        if len(self.records) >= needed or not self.graph.has_unseen_drafts:
            return True
        # A short wall budget can justify planning before the whole portfolio.
        return self.remaining() - self.reserve() < 360.

    def _llm_failure_fields(self, exc, stage):
        """Keep a bounded local failure trace without source text or locals."""
        fields = {"error": type(exc).__name__, "stage": stage,
                  "frames": [{"file": Path(frame.filename).name,
                              "function": frame.name, "line": frame.lineno}
                             for frame in traceback.extract_tb(exc.__traceback__)[-8:]]}
        redact = getattr(self.planner, "_redact", None)
        if callable(redact):
            try:
                # Redact before truncation: a cut-off credential must not evade
                # the planner's exact-key replacement.
                fields["message"] = redact(str(exc))[:2000]
            except Exception:
                pass
        return fields

    def _ask(self, *, idle=False, _feedback_depth=0):
        if getattr(self, "_supervised_confirmation_consumed", False) or getattr(self, "_ranking_selection_lock", None):
            raise RuntimeError("Planner is closed after final confirmation")
        if not self.planner.available:
            return False
        # Do not hold ordinary planning hostage to a coding phase that can no
        # longer afford both calls plus the independently held final review.
        self._release_unaffordable_coding_phase()
        slots = self.config.max_trials - len(self.records)
        if slots <= 0:
            return False
        if self.config.llm_loop == "adaptive":
            if not idle and not self._baseline_ready():
                return False
            if len(self.records) < 3:
                return False
            pending_budget = min(self.config.trial_seconds, max(0., self.remaining() - self._search_reserve() - 3.))
            pending = (self.graph.pending_affordability(pending_budget) if hasattr(self.graph, "pending_affordability")
                       else {"affordable_count": self.graph.pending_count})
            if pending["affordable_count"]:
                self._planning_skipped_pending += 1
                return False
            # Fresh measured evidence permits planning. A failed request may
            # retry once on the same evidence, with the Planner's explicit
            # attempt receipt; a valid empty response does not renew itself.
            evidence_count = len(self.records) + len(getattr(self, "research_results", []))
            new_tool_result = len(getattr(self, "research_results", [])) > getattr(self, "_last_plan_research_count", 0)
            recent = [float(r.get("elapsed_seconds", 0.)) for r in self.records[-12:]
                      if r.get("status") == "ok" and r.get("elapsed_seconds", 0.) > 0.]
            mean_api = self.planner.wall_seconds / max(1, self.planner.calls)
            # Batch cheap measurements; no lifetime request quota. A completed
            # research tool is its own event and receives prompt feedback.
            batch = max(1, min(4, math.ceil(mean_api / max(1., float(np.median(recent)) if recent else 30.))))
            last = self.records[-1] if self.records else {}
            fresh_llm_feedback = (last.get("candidate", {}).get("origin") == "llm"
                and len(self.records) > getattr(self, "_last_plan_primary_count", 0))
            if fresh_llm_feedback:
                batch = 1
            retry = getattr(self.planner, "planning_attempt_status", lambda: {})()
            same_evidence_retry = (retry.get("retry_allowed", False)
                and retry.get("evidence_key") == f"{len(self.records)}:{len(getattr(self, 'research_results', []))}")
            if (not new_tool_result and not idle
                    and len(self.records) - getattr(self, "_last_plan_primary_count", 0) < batch
                    and not same_evidence_retry):
                return False
            if (not idle and self.config.policy in {"portfolio", "optuna"} and self.graph.external_streak >= 2
                    and self.graph.has_unseen_drafts):
                return False
        allowance = self._llm_allowance()
        if allowance < 20:
            return False
        parents = (self.graph.exploration_frontier(limit=6) if hasattr(self.graph, "exploration_frontier")
                   else self.graph.ranked()[:3])
        decision_state = self._cached_decision_state() if getattr(self, "_supervised_guard_enabled", False) else None
        search_state = {"phase": "adaptive_search", "primary_attempts": len(self.records),
            "phase_seconds": getattr(self, "_search_phase_accounting", {}).get("seconds", {}),
            "coverage": self.graph.search_coverage() if hasattr(self.graph, "search_coverage") else {},
            "frontier": [{"trial_id": r["trial_id"], "family": r["candidate"]["family"],
                "score": r.get("score"), "primary_seconds": r.get("elapsed_seconds"),
                "publication_state": candidate_decision(r["candidate"], decision_state).get("state")
                    if decision_state else "unknown"} for r in parents],
            "pending": self.graph.pending_affordability(min(self.config.trial_seconds, max(0., self.remaining() - self._search_reserve() - 3.)))
                if hasattr(self.graph, "pending_affordability") else {"pending_count": self.graph.pending_count},
            "next_admission": getattr(self, "_next_admission_budget", None),
            "selection_policy": "Exploration may use valid unconfirmed/negative recipes; final comparison still requires exact checks. Weak single models may be components of separately validated whole blends."}
        try:
            self._last_plan_record_count = len(self.records) + len(getattr(self, "research_results", []))
            self._last_plan_primary_count = len(self.records)
            self._last_plan_research_count = len(getattr(self, "research_results", []))
            self._planning_rounds += 1
            reserved = 2 if (self.config.llm_loop != "adaptive" and self.config.llm_features and not self._coding_phase_attempted
                             and not getattr(self, "_coding_phase_budget_released", False)) else 0
            with self._preserve_llm_calls(reserved):
                proposed = self.planner.propose(self.task.profile, self.records, parents, allowance,
                    context={"search_state": search_state, "remaining_wall_seconds": round(self.remaining(), 2),
                             "refit_reserve_seconds": round(self.reserve(), 2),
                             "review_reserve_seconds": round(self._review_wall_reserve(), 2),
                             "trial_slots_remaining": slots, "max_new_candidates": min(slots, 2),
                             "per_trial_seconds": self.config.trial_seconds, "threads": self.config.threads, "memory_mb": self.config.memory_mb,
                             **(self._admission_context() if self._supervised_guard_enabled else {}),
                             "pending_candidates": self.graph.pending_count,
                             "research_results": getattr(self, "research_results", []),
                             "secondary_fit_slots_remaining": max(0, getattr(self, "max_secondary_fits", 8) - getattr(self, "secondary_fits_attempted", 0)),
                             "remaining_builtin_recipes": self.graph.remaining_builtin_recipes()},
                    evidence_key=f"{len(self.records)}:{len(getattr(self, 'research_results', []))}")
            proposal_request = copy.deepcopy(getattr(self.planner, "_last_successful_request", None))
            action_completed = False
            for action in getattr(self.planner, "pending_research_actions", [])[:1]:
                if action.get("tool") in {"propose_blend", "propose_stack"}:
                    compiled = self._compile_ensemble_action(action)
                    if compiled is not None:
                        proposed.append(compiled)
                    action_completed = True
                elif action.get("tool") == "propose_family_transfer":
                    compiled = self._compile_family_transfer_action(action)
                    if compiled is not None:
                        proposed.append(compiled)
                    action_completed = True
                else:
                    action_completed = self._research_action(action) or action_completed
            queued = self.graph.enqueue(proposed[:slots], allowance=min(self.config.trial_seconds, max(0., self.remaining() - self._search_reserve() - 3.)))
            self._proposals_enqueued += queued
            self.journal.emit("llm_proposals", count=len(proposed), accepted_count=len(proposed),
                              queued_count=queued, planning_round=self._planning_rounds,
                              loop=self.config.llm_loop, time_allowance_seconds=round(allowance, 3))
            if self.graph.last_enqueue_rejections:
                feedback = getattr(self.planner, "record_proposal_rejections", None)
                if callable(feedback):
                    feedback(self.graph.last_enqueue_rejections, proposed[:slots], proposal_request)
                self.journal.emit("llm_proposals_rejected", reasons=self.graph.last_enqueue_rejections)
            if (action_completed and not queued and self.config.llm_loop == "adaptive"
                    and _feedback_depth < 1):
                # Interpret measured tool feedback promptly, but bound the
                # synchronous tool chain before returning to the model loop.
                self._ask(idle=True, _feedback_depth=_feedback_depth + 1)
            return queued > 0 or action_completed
        except Exception as exc:
            self.journal.emit("llm_degraded", **self._llm_failure_fields(exc, "planning"))
            return False

    def _coding_candidate(self):
        if getattr(self, "_supervised_confirmation_consumed", False) or getattr(self, "_ranking_selection_lock", None):
            raise RuntimeError("Coding is closed after final confirmation")
        """Ask the LLM for a new transformation grounded in a real model result.

        This phase has its own scheduling slot. A ready-made feature formula is
        never substituted for a missing LLM proposal or counted as generated code.
        """
        self._release_unaffordable_coding_phase()
        if (self._coding_phase_attempted or getattr(self, "_coding_phase_budget_released", False)
                or not self.config.llm_features
                or len(self.records) < 3 or not self.successes):
            return None
        if self.config.llm_loop == "adaptive" and not self._baseline_ready():
            return None
        if any(record.get("feature_applied") for record in self.records):
            self._coding_phase_attempted = True
            self._coding_phase_outcome = "already_executed_in_search"
            return None
        if not self.planner.available:
            return None
        parent = self.graph.ranked()[0]
        allowance = self._llm_allowance(parent["candidate"], maximum=180.)
        reserved = (self.planner.budget_status()["calls_reserved_for_review"]
                    if hasattr(self.planner, "budget_status") else 0)
        if allowance < 40 or self.planner.max_calls - self.planner.calls < 2 + reserved:
            return None
        if (hasattr(self.planner, "budget_status")
                and not self.planner.budget_status()["can_start_codegen"]):
            return None
        self._coding_phase_attempted = True
        self._coding_phase_outcome = "proposal_requested"
        self.journal.emit("coding_phase_started", parent_id=parent["trial_id"],
                          measured_parent_score=parent["score"])
        try:
            # The following run-loop call to code_features has a separately
            # recomputed wall allowance, including the full-data refit reserve.
            with self._preserve_llm_calls(1):
                candidate = self.planner.propose_code(self.task.profile, parent,
                                                       remaining_seconds=allowance)
            if candidate is None:
                self._coding_phase_outcome = "no_hypothesis_selected"
                self.journal.emit("coding_phase_skipped", reason=self._coding_phase_outcome)
                return None
            if not self.planner.available:
                self._coding_phase_outcome = "coder_budget_unavailable_after_hypothesis"
                self.journal.emit("coding_phase_skipped", reason=self._coding_phase_outcome)
                return None
            candidate = sanitize(candidate)
            if not candidate.get("feature_request"):
                raise ValueError("Coding hypothesis did not include feature_request")
            self._coding_phase_outcome = "scheduled"
            self.graph.mark_seen(candidate)
            self.journal.emit("coding_hypothesis_selected", parent_id=parent["trial_id"],
                              hypothesis=candidate.get("hypothesis"))
            return candidate
        except Exception as exc:
            self._coding_phase_outcome = "proposal_failed"
            self.journal.emit("coding_phase_failed", **self._llm_failure_fields(exc, "code_hypothesis"))
            return None

    def _final_review(self):
        if getattr(self, "_supervised_confirmation_consumed", False) or getattr(self, "_ranking_selection_lock", None):
            raise RuntimeError("Review must precede final confirmation")
        if not getattr(self.config, "llm", False) or self.config.llm_loop != "adaptive" or not self.records:
            return
        recovery = self.planner.recovery_status("review") if hasattr(self.planner, "recovery_status") else {}
        delay = max(0., float(recovery.get("next_retry_seconds", 0.)))
        if delay and self.remaining() - self.reserve() - 8. >= delay + 20.:
            self.journal.emit("llm_review_recovery_wait", seconds=delay)
            time.sleep(delay)
        allowance = max(0., min(180., self.remaining() - self.reserve() - 8.))
        if allowance < 20:
            self.journal.emit("llm_review_skipped", reason="refit_and_publication_reserve")
            return
        parents = self.graph.ranked()[:1]
        last_llm = next((r for r in reversed(self.records) if r.get("origin") == "llm"), None)
        if last_llm and last_llm not in parents:
            parents.append(last_llm)
        try:
            outcome = self.planner.review(self.task.profile, self.records, parents, allowance,
                                           research_results=self.research_results)
            atomic_json(self.directory / "llm_final_review.json", outcome)
            self.journal.emit("llm_final_review", status=outcome.get("status"),
                              time_allowance_seconds=round(allowance, 3))
        except Exception as exc:
            self.journal.emit("llm_review_failed", **self._llm_failure_fields(exc, "final_review"))

    def finalize(self):
        state = self.select(final=True)
        if state is None or not self.config.refit:
            return
        self.reserve()
        original = copy.deepcopy(state)
        indexed = {r["trial_id"]: (r, valid, pred) for r, valid, pred in self.successes}
        costs = self._refit_cost_estimates
        refits = self.refit_records
        available = max(0., self.remaining() - 10.)
        ordered = sorted(state["members"], key=lambda m: (-m["weight"], costs[m["trial_id"]]))
        ranking = self.task.task_type == "ranking"
        sealed_supervised = getattr(self, "_supervised_guard_enabled", False)
        plan = {"scope": "full_training_refit_without_outer_labels", "available_seconds": available,
                "requested_trial_ids": [m["trial_id"] for m in ordered],
                "estimated_seconds": {m["trial_id"]: costs[m["trial_id"]] for m in ordered},
                "budget_excluded": [], "completed_trial_ids": [], "incomplete_trial_ids": [],
                "published_trial_ids": [], "rejected_publications": [], "status": "planned"}

        def as_member(record):
            return {"trial_id": record["trial_id"], "weight": 1., "candidate": record["candidate"],
                    "best_iteration": record.get("best_iteration"), "trial_seconds": record["elapsed_seconds"]}

        members = []
        if sealed_supervised:
            # Refit exactly the sealed composition or keep its existing trained
            # predictions. Partial completion cannot create an untested blend.
            if sum(costs[m["trial_id"]] for m in ordered) <= available:
                members = ordered
            else:
                plan["budget_selection"] = "retain_locked_validation_models"
        elif ranking:
            # Never create a new unconfirmed ranking blend by dropping members.
            if sum(costs[m["trial_id"]] for m in ordered) <= available:
                members = ordered
            else:
                baseline_id = state.get("selection_guard", {}).get("baseline_trial_id")
                if baseline_id in indexed and costs[baseline_id] <= available:
                    members = [as_member(indexed[baseline_id][0])]
                    plan["ranking_fallback"] = "predeclared_clean_baseline"
        else:
            if sum(costs[m["trial_id"]] for m in ordered) <= available:
                members = ordered
            elif self.task.task_type in {"classification", "regression"}:
                # At most max_models (<=5) original members: enumerate affordable
                # subsets on the same already-used inner predictions. Weight alone
                # is not an individual quality ranking. Also allow a better cheap
                # single recipe already observed during search.
                alternatives = []
                for mask in range(1, 1 << len(ordered)):
                    subset = [m for i, m in enumerate(ordered) if mask & (1 << i)]
                    if sum(costs[m["trial_id"]] for m in subset) <= available:
                        alternatives.append(subset)
                alternatives.extend([as_member(r)] for r, _, _ in self.successes
                                    if costs[r["trial_id"]] <= available)
                sign = -1. if direction(self.task.metric) == "minimize" else 1.
                best_utility = -np.inf
                for subset in alternatives:
                    total = sum(m["weight"] for m in subset)
                    valid = sum(m["weight"] * indexed[m["trial_id"]][1] for m in subset) / total
                    utility = sign * float(score_predictions(self.y_valid, valid, self.task.metric))
                    if utility > best_utility:
                        best_utility, members = utility, subset
                plan["budget_selection"] = "best_affordable_inner_subset_or_observed_single"
            if not members and self.task.task_type not in {"classification", "regression"}:
                affordable = [r for r, _, _ in self.successes if costs[r["trial_id"]] <= available]
                if affordable:
                    members = [as_member(max(affordable, key=lambda r: r["utility"]))]
                    plan["affordable_alternative"] = True
        planned_ids = {m["trial_id"] for m in members}
        plan["planned_trial_ids"] = [m["trial_id"] for m in members]
        plan["budget_excluded"] = [m["trial_id"] for m in ordered if m["trial_id"] not in planned_ids]
        plan["estimated_seconds"].update({m["trial_id"]: costs[m["trial_id"]] for m in members})
        atomic_json(self.directory / "refit_plan.json", plan)
        completed, predictions = [], {}

        def publish():
            # Only full-row, complete-iteration fits enter this artifact. A failed
            # participant cannot remain disguised as a fully refitted ensemble.
            total = sum(m["weight"] for m in completed)
            selected = [{**m, "weight": m["weight"] / total} for m in completed]
            if sealed_supervised and len(completed) != len(original["members"]):
                return
            changed = {m["trial_id"] for m in selected} != {m["trial_id"] for m in original["members"]}
            postprocess = ({"kind": "identity", "reason": "refit_members_changed"} if changed
                           else copy.deepcopy(original.get("postprocess", {"kind": "identity"})))
            updated = copy.deepcopy(original)
            weights = np.zeros(len(self.successes))
            positions = {r["trial_id"]: i for i, (r, _, _) in enumerate(self.successes)}
            for member in selected:
                weights[positions[member["trial_id"]]] = member["weight"]
            valid = sum(m["weight"] * indexed[m["trial_id"]][1] for m in selected)
            valid = apply_postprocess(valid, postprocess)
            # This is the unchanged inner prediction of each recipe, never a
            # full-trained model scored on rows it has now learned from.
            if self.task.task_type in {"classification", "regression", "ranking"}:
                score = float(score_predictions(self.y_valid, valid, self.task.metric,
                    groups=self.task.groups[self.valid_idx] if ranking else None))
            else:
                score = original.get("score")
                if changed:
                    rejection = {"reason": "unsupervised_selection_changed_without_quality_confirmation",
                        "trial_ids": [m["trial_id"] for m in selected],
                        "scope": "Keep the selected cluster model or bounded anomaly blend until its complete refit"}
                    plan["rejected_publications"].append(rejection)
                    self.journal.emit("refit_publication_rejected", **rejection)
                    return
            incumbent_score = (self.best_state or original).get("score")
            if self.task.task_type in {"classification", "regression", "ranking"}:
                sign = -1. if direction(self.task.metric) == "minimize" else 1.
                if (incumbent_score is not None and math.isfinite(float(incumbent_score))
                        and (not math.isfinite(score) or sign * (score - incumbent_score) < -1e-12)):
                    rejection = {"reason": "inferior_inner_quality_after_member_removal",
                        "trial_ids": [m["trial_id"] for m in selected],
                        "candidate_inner_score": score, "incumbent_inner_score": incumbent_score,
                        "scope": "Unchanged inner predictions, not measured full-refit test quality"}
                    plan["rejected_publications"].append(rejection)
                    self.journal.emit("refit_publication_rejected", **rejection)
                    return
            updated.update(weights=weights, members=selected, postprocess=postprocess, score=score,
                           pre_refit_score=original.get("score"),
                           score_scope="inner_predictions_of_original_fits_not_full_refit_quality",
                           refit_selection={"complete": True, "members_changed": changed,
                                            "original_trial_ids": plan["requested_trial_ids"]})
            if plan.get("ranking_fallback"):
                updated["refit_selection"]["ranking_fallback"] = plan["ranking_fallback"]
            blended = sum(m["weight"] * predictions[m["trial_id"]] for m in selected)
            blended = apply_postprocess(blended, postprocess)
            self._write(blended, "full_data_refit", score, members=selected)
            self.best_state = updated
            atomic_json(self.directory / "selection.json", updated)
            np.savez_compressed(self.directory / "selected_predictions.npz", valid_pred=valid, test_pred=blended,
                                valid_idx=self.valid_idx)
            np.savez_compressed(self.directory / "final_test_predictions.npz", test_pred=blended)
            plan["published_trial_ids"] = [m["trial_id"] for m in selected]

        for number, member in enumerate(members):
            available = self.remaining() - 5.
            cost = costs[member["trial_id"]]
            if available < cost:
                plan["incomplete_trial_ids"].append(member["trial_id"])
                continue
            candidate = copy.deepcopy(member["candidate"])
            best_iteration = member.get("best_iteration")
            key = None
            if best_iteration and int(best_iteration) > 0:
                # An explicit proposal may contain its own best_iteration. The
                # worker gives that alias priority, so discard it in favor of
                # the iteration count actually measured on our validation.
                candidate["params"].pop("best_iteration", None)
                key = {"catboost": "iterations", "lightgbm": "n_estimators", "xgboost": "n_estimators",
                       "extra_trees": "n_estimators", "histgb": "max_iter", "tabm": "max_epochs",
                       "anomaly_ensemble": "n_estimators", "isolation_forest": "n_estimators",
                       "lightgbm_ranker": "n_estimators", "catboost_ranker": "iterations"}.get(candidate["family"])
                if key:
                    candidate["params"][key] = int(best_iteration)
            future_cost = sum(costs[m["trial_id"]] for m in members[number + 1:])
            allowance = min(available, max(cost, available - future_cost))
            r, _, p = self.run_trial(sanitize(candidate, refit=True), "refit_" + member["trial_id"], allowance, full=True)
            if r["status"] == "ok":
                metadata = r.get("metadata") or {}
                full_rows = (r.get("actual_training_rows") == len(self.task.X)
                             and r.get("actual_validation_rows") == 0)
                if self.task.task_type in {"classification", "regression", "ranking"}:
                    full_rows = full_rows and r.get("actual_training_target_rows") == len(self.task.X)
                exact_count = candidate["family"] in {"catboost", "lightgbm", "xgboost", "extra_trees",
                                                      "histgb", "catboost_ranker", "lightgbm_ranker", "tabm"}
                requested = int(best_iteration) if key and best_iteration else None
                actual = r.get("best_iteration")
                iterations_complete = (isinstance(actual, (int, np.integer)) and actual >= requested
                                       if exact_count and requested else not metadata.get("cooperative_deadline_reached", False))
                solver_state = metadata.get("text_solver", metadata.get("linear_solver", {}))
                optimizer_family = candidate["family"] in {"linear", "text_linear"}
                if optimizer_family:
                    iterations_complete = (solver_state.get("converged") is True
                        and not metadata.get("cooperative_deadline_reached", False))
                if candidate["family"] == "tabm":
                    neural = metadata.get("tabm", {})
                    constant = (neural.get("model") == "constant_single_training_class"
                                and neural.get("neural_model_trained") is False)
                    iterations_complete = constant or bool(
                        neural.get("full_refit") is True
                        and neural.get("validation_labels_used") is False
                        and neural.get("stop_reason") == "fixed_epochs_completed"
                        and neural.get("epochs_completed") == neural.get("fixed_epochs_requested")
                        and isinstance(neural.get("epochs_completed"), int)
                        and neural["epochs_completed"] > 0
                        and (requested is None or neural["epochs_completed"] == requested))
                naturally_converged = (candidate["family"] == "lightgbm"
                    and metadata.get("full_fit_natural_convergence") is True
                    and not metadata.get("cooperative_deadline_reached", False)
                    and isinstance(actual, (int, np.integer)) and actual > 0)
                capacity_complete = bool((iterations_complete or naturally_converged)
                                         and not fit_capacity_incomplete(metadata))
                complete = bool(full_rows and capacity_complete and p is not None)
                r["refit_completion"] = {"full_training_rows": bool(full_rows),
                    "requested_iterations": requested, "actual_iterations": actual,
                    "iteration_contract": ("fixed_count" if exact_count and requested else
                        "converged_fit" if optimizer_family else "backend_completed"),
                    "solver_converged": solver_state.get("converged") if optimizer_family else None,
                    "iterations_complete": bool(iterations_complete), "complete": complete,
                    "full_fit_natural_convergence": naturally_converged,
                    "fit_capacity_complete": capacity_complete,
                    "cooperative_deadline_reached": bool(metadata.get("cooperative_deadline_reached", False))}
                if not complete:
                    r.update(status="incomplete_refit", failure={"category": "incomplete_full_refit",
                             "quality_measured": False, "message": "Full rows and requested fit capacity were not both confirmed"})
                if r.get("path"):
                    atomic_json(Path(r["path"]) / "evidence.json", r)
            refits.append(r)
            atomic_json(self.directory / "refits.json", refits)
            if r["status"] != "ok":
                plan["incomplete_trial_ids"].append(member["trial_id"])
                continue
            predictions[member["trial_id"]] = p
            self.refitted_models[member["trial_id"]] = r
            completed.append(member)
            plan["completed_trial_ids"].append(member["trial_id"])
            if (not ranking and not sealed_supervised) or len(completed) == len(members):
                publish()
            atomic_json(self.directory / "refit_plan.json", plan)
        plan["status"] = ("complete_selection_published" if plan["published_trial_ids"]
                          else "validation_models_fallback_no_complete_selection")
        if not plan["published_trial_ids"]:
            original["refit_selection"] = {"complete": False, "reason": plan["status"]}
            self.best_state = original
            atomic_json(self.directory / "selection.json", original)
        atomic_json(self.directory / "refit_plan.json", plan)
        atomic_json(self.directory / "refits.json", refits)

    def _run_sync_search(self):
        self.sequential_search = SequentialSearch(self)
        self.sequential_search.run()

    def run(self):
        self._run_sync_search()
        self._fit_automatic_blend()
        self._automatic_recipe_checks()
        self._final_review()
        self.finalize()
        usage = self.planner.summary()
        llm_records = [record for record in self.records if record.get("origin") == "llm"]
        activity = {"loop": self.config.llm_loop, "generated_features_enabled": self.config.llm_features,
                    "coding_phase_attempted": self._coding_phase_attempted,
                    "coding_phase_budget_released": getattr(self, "_coding_phase_budget_released", False),
                    "coding_phase_outcome": self._coding_phase_outcome,
                    "planning_rounds": self._planning_rounds, "proposals_enqueued": self._proposals_enqueued,
                    "planning_skipped_pending": self._planning_skipped_pending,
                    "pending_candidates_at_finish": self.graph.pending_count,
                    "proposal_rejections_by_reason": dict(self.graph.proposal_rejections_by_reason),
                    "llm_trials_attempted": len(llm_records),
                    "llm_trials_trained": sum(record.get("training_completed", False) for record in llm_records),
                    "llm_trials_successful": sum(record["status"] == "ok" for record in llm_records),
                    "feature_requests": sum(record.get("feature_requested", False) for record in self.records),
                    "feature_executed_trials": sum(record.get("feature_executed", False) for record in self.records),
                    "feature_applied_trials": sum(record.get("feature_applied", False) for record in self.records),
                    "llm_feature_trials_trained": sum(record.get("feature_applied", False) and record.get("training_completed", False) for record in llm_records),
                    "feature_rejected_without_training": sum(record.get("feature_requested", False)
                        and not record.get("feature_applied", False) and not record.get("training_completed", False)
                        for record in self.records)}
        limitations = []
        if self.task.task_type == "anomaly_detection":
            limitations.append("Anomaly LLM exploration uses label-free score/perturbation diagnostics, not observed ROC AUC/AP. When an initial built-in anchor succeeds it retains at least 75% final weight; otherwise an emergency fallback is reported. Exploratory changes can still hurt detection quality.")
        if self.task.task_type == "ranking":
            limitations.append("Ranking uses one reserved-query confirmation comparison after search. Small samples and full-data refitting still prevent any guarantee of outer improvement.")
        if self.task.task_type == "clustering":
            limitations.append("Cluster selection uses a bounded sample in one fixed train-fitted geometry; cluster identifiers are not averaged. It does not establish semantic ground-truth clusters.")
        if getattr(self, "_supervised_guard_enabled", False):
            limitations.append("Supervised LLM ancestry requires positive exact-recipe secondary evidence. A feasible independent reserve is used once; when its X-only retention policy rejects it, selection uses explicitly adaptive development evidence, including earlier rolling windows for time data. Neither route guarantees outer improvement or superiority over an independently budgeted run. Full refits are not directly scored by these checks.")
        if not usage.get("successful_calls", 0):
            limitations.append("No schema-valid configured LLM response was obtained; measured model results describe the built-in search.")
        elif not activity["llm_trials_trained"]:
            limitations.append("LLM responses were received, but no LLM-origin model training was confirmed in this run.")
        if activity["feature_requests"] and not activity["feature_applied_trials"]:
            limitations.append("Generated features were requested, but no candidate received successfully transformed feature frames.")
        report = {
            "run_directory": str(self.directory), "run_id": self.run_id,
            "status": "completed" if self.successes else "no_trained_submission",
            "task_type": self.task.task_type,
            "target": self.task.target, "metric": self.task.metric, "policy": self.config.policy,
            "llm_available": self.llm_initially_available, "llm_enabled": self.config.llm,
            "requested_llm": getattr(self, "requested_llm", self.config.llm),
            "effective_llm_disabled_reason": getattr(self, "effective_llm_disabled_reason", None),
            "llm_usage": usage,
            "llm_activity": activity,
            "architecture": self.sequential_search.summary()["architecture"],
            "harness": {"execution": "sync", "enabled": False},
            "sequential_search": self.sequential_search.summary(),
            "time_budget": {"mode": self.config.budget_mode,
                "primary_limit": self.config.max_trials,
                "primary_limit_source": self.config.primary_limit_source,
                "secondary_limit": self.max_secondary_fits,
                "secondary_limit_source": self.config.secondary_limit_source,
                "deadline_seconds": self.config.seconds,
                "refit_reserve_seconds": self.reserve(),
                "remaining_seconds_at_report": self.remaining(),
                "prediction_storage": getattr(self, "_search_storage_budget", None),
                "estimates_are_hard_timeouts_not_completion_guarantees": True},
            "search_expansion": self.graph.expansion_summary(),
            "parameter_tuning": (self.graph.parameter_tuner.diagnostics()
                                 if getattr(self.graph, "parameter_tuner", None) is not None else
                                 {"enabled": False, "optimizer": None}),
            "research_tools": {"actions_completed": len(self.research_results),
                               "results": self.research_results,
                               "secondary_fits_enter_ensemble": False},
            "secondary_fit_budget": {"limit": self.max_secondary_fits,
                "actual": self.secondary_fits_attempted,
                "cache_hits": sum(r.get("reused_model_fits", 0) for r in self.research_results)},
            "screening": self.screening.summary(),
            "llm_response_observed": usage.get("successful_calls", 0) > 0,
            "evaluation_kind": "internal_validation_only", "split": self.split_info,
            "selection_metric": self.selection_metric,
            "selection_kind": self.task.profile["selection_kind"],
            "split_hash": self.split_hash, "training_rows": len(self.task.X),
            "validation_rows": len(self.valid_idx), "test_rows": len(self.task.X_test),
            "trials_attempted": len(self.records), "trials_successful": len(self.successes),
            "refits_attempted": len(self.refit_records),
            "refits_successful": sum(record["status"] == "ok" for record in self.refit_records),
            "submission_provenance": self.submission_state,
            "first_submission_seconds": self.first_submission_seconds,
            "last_submission_seconds": self.last_submission_seconds,
            "engine_wall_seconds": time.monotonic() - self.start,
            "budget_seconds": self.config.seconds, "threads": self.config.threads,
            "peak_worker_rss_mb": self.peak_worker_mb,
            "selection": self.best_state, "platform_score": None,
            "limitations": limitations,
        }
        atomic_json(self.directory / "report.json", report)
        atomic_json(self.task.task_dir / "frankenml_report.json", report)
        self.journal.emit("finished", score=(self.best_state or {}).get("score"),
                          trials=len(self.records), successful=len(self.successes), remaining_seconds=self.remaining())
        if not self.successes:
            errors = "; ".join(f"{record['candidate']['family']}: {str(record.get('error', 'failed'))[-500:]}"
                               for record in self.records[-3:])
            raise RuntimeError("No model trained successfully; only a diagnostic prior was written. " +
                               (errors or "No model trial completed within the available budget."))


def main():
    def stop_requested(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, stop_requested)
    task_path = Path(sys.argv[1])
    start = float(sys.argv[2]) if len(sys.argv) > 2 else time.monotonic()
    run_id = sys.argv[3] if len(sys.argv) > 3 else None
    Engine(task_path, start, run_id=run_id).run()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise

