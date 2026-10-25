"""Portable research procedures compiled into the flat submission.

These are instructions and measured run-local memory, not pretrained weights,
dataset recipes or a claim that an experiment will improve hidden-test quality.
"""
from __future__ import annotations

import hashlib
import json
import math
import os


def toolkit_enabled():
    return os.environ.get("FRANKEN_LLM_TOOLKIT", "1") != "0"


def research_skills(task: dict, profile: dict) -> list[dict]:
    supervised = task.get("task_type") in {"classification", "regression"}
    cards = [{
        "id": "hypothesis_validation",
        "procedure": [
            "State an observed weakness, a proposed mechanism and an observable refutation separately.",
            "Read decision_options and selection_policy. Primary gains alone cannot promote supervised LLM recipes: validate exact promising changes, revise rejected ones, or retain the automatic anchor. Changed descendants do not inherit confirmation; spend the finite secondary-fit budget on a few falsifiable hypotheses.",
            "Feature importance measures model usage, not missing causal signal: a low value does not establish that a feature is underused. One-dimensional error slices do not establish an interaction. Test those explanations as hypotheses.",
            "After a fit, compare the stated refutation criterion with the actual score and affected slices. Report partial support when overall quality improves but a predicted slice correction does not occur; one split does not prove the mechanism.",
            "Change one component; preserve generated code explicitly with its exact parent SHA unless testing its removal.",
            ("Use inspect_trial to retrieve forgotten outcomes. Use validate_recipe_pair for promising or contradictory supervised changes before spending the remaining budget on refinement."
             if supervised else "Use inspect_trial to retrieve forgotten outcomes. Additional-fold research validation is unavailable for this task route; use its supplied diagnostics and selection metric."),
            "Supported additional folds use primary training rows only. They are adaptive development diagnostics, not an untouched test or proof of causality. Compare the same metrics and slices.",
            ("For validate_recipe_pair or ablate_feature_code, optional folds=2..4 requests a complete group-aware CV partition, or strictly earlier expanding windows for temporal data. Omitting folds preserves the legacy two additional holdouts; do not describe those as full CV. Four paired folds can consume all eight allowed secondary fits. Check requested versus completed folds, coverage, per-fold gains and descriptive standard deviation; missing folds invalidate full-request confirmation, even when the available mean is positive."
             if supervised else "Do not request supervised CV for this task route."),
        ],
        "tools": ["inspect_trial"] + (["validate_recipe_pair"] if supervised else []),
    }]
    if supervised:
        cards.append({
            "id": "semantic_feature_ablation",
            "procedure": [
                "Use dictionary descriptions, units and observed error slices to choose a small feature hypothesis. Column spelling or importance alone does not establish a physical relationship.",
                "For comparable directional quantities consider a dimensionless asymmetry or nonnegative log difference; for a count and its exposure consider a rate. Handle zero, missing and nonfinite values explicitly; choose an epsilon consistent with units. Preserve original columns.",
                "A numeric code may also deserve a prefixed nominal copy only if the dictionary supports that interpretation. Never encode row IDs or infer meaning solely from cardinality.",
                "Implement at most 24 new row-local X-only columns using feature_request. Do not fit aggregates, use labels or depend on row order in generated code. A new feature_request replaces generated code; compare against a parent without generated code for a clean additive ablation. When changing model settings, retain the exact parent's feature_code_sha256.",
                "Ablate one representation with the same parent model, seed, split and weights. Check its own metric and marginal ensemble value; an adaptive blend gain or an uncertainty interval covering zero is a promising hypothesis, not proof of improvement.",
                "Generated code requires a complete positive ablate_feature_code result for the exact recipe before final eligibility. A stronger model versus another baseline does not prove the code helps. After changing model settings, repeat this matched ablation; negative or incomplete evidence cannot authorize publication.",
            ],
            "tools": ["feature_request", "inspect_trial", "ablate_feature_code", "validate_recipe_pair"],
        })
    if task.get("task_type") == "classification":
        cards.append({
            "id": "imbalanced_classification",
            "procedure": [
                "For macro F1 inspect every class's support, precision, recall and confusions; overall accuracy can hide failure.",
                "Check training-label ambiguity before trying to fit contradictory identical features. Empirical bounds describe supplied training rows, never future-test ceilings.",
                "Separate probability estimation from the class decision. Compare class_weight_power and feature changes on the declared metric. The executor has a fixed guarded prior correction, not an arbitrary class-threshold tool; a decision gain does not imply better calibrated probabilities.",
                "A very early best_iteration may reflect a noisy rare-class metric. Inspect learning curves and repeat a locked recipe across group-disjoint splits before concluding that more trees overfit.",
            ],
            "tools": ["inspect_trial", "validate_recipe_pair", "class_weight_power"],
        })
    elif task.get("task_type") == "regression":
        cards.append({
            "id": "repeated_entity_regression",
            "procedure": [
                "Check time order, repeated-entity evidence and train/test support before constructing historical features.",
                "Use temporal_history only with schema-derived keys. Every target-history and covariate-lag value must come from strictly earlier training times; same-period rows cannot reveal each other's targets.",
                "Optional fitted history tools: lag_columns='auto' selects a numeric lag from training labels only (lag_max_columns=1 initially); include_time_gap and include_target_trend add period gaps and past target slopes. Test these separately against the unchanged parent; they are not enabled by default.",
                "Use fitted metadata to name actual selected lag columns; an auto request is not evidence that any particular column was used. Inspect the parent's effective configuration before describing its available representations.",
                "Compare history coverage and errors for known/new entities and categories. Improvement on known entities can hide cold-start degradation.",
                "Evaluate RMSE on the original target scale, inspect tail contribution and signed residuals. Robust residual losses and log targets are hypotheses, not universally superior objectives.",
                "Validate a promising historical change on multiple earlier windows and lock choices before scoring the outer diagnostic period.",
            ],
            "tools": ["temporal_history", "inspect_trial", "validate_recipe_pair"],
        })
    if profile.get("shift") and task.get("task_type") == "classification":
        cards.append({
            "id": "distribution_support",
            "procedure": [
                "Unlabeled test features may reveal covariate shift and new categories, not test accuracy or target priors.",
                "Evaluate changes on matched validation rows and report support failures. Conditional domain weights are training choices, not a substitute for a realistic validation split.",
            ],
            "tools": ["domain_weighting", "validate_recipe_pair"],
        })
    if toolkit_enabled():
        cards.append({"id": "inspect_before_transform", "procedure": [
            "Use inspect_data for one to three schema-derived columns: train/validation/test distributions, train-defined bins, missingness, tails, new categories, and text length. Test features reveal support, never test accuracy or labels.",
            "A distribution shift or skew is an observation, not a proof that normalization improves prediction. State the expected model benefit and a numerical rejection criterion.",
            "Use inspect_errors on an existing supervised trial to locate concentrated validation loss in named features, including generated features. These adaptively chosen slices are descriptive; classification slices use log loss even when the task metric is F1/AUC.",
            "Use exact parent overrides for one change. Opt-in fitted_transforms learn quantiles, clipping and group covariate statistics on training X only. No target encoding; never fit generated row-wise code across rows.",
            "Inspect generated code with inspect_trial and its page continuation before attributing a gain to a formula. For a clean entire-program ablation use ablate_feature_code; it locks model and structured settings on identical secondary training splits.",
            "Read negative and mixed secondary outcomes in research_memory. Declare acceptance_criterion before validation and follow its machine evaluation; accurate citations alone do not validate your interpretation.",
        ], "tools": ["inspect_data", "inspect_trial"] +
            (["inspect_errors", "ablate_feature_code", "fitted_transforms"] if supervised else [])})
        if supervised:
            cards.append({"id": "representation_family_transfer", "procedure": [
                "Check the full experiment ledger for underexplored families before repeatedly tuning the same branch. A successful representation may need a different learner; family diversity is a hypothesis, never a quota or proof of gain.",
                "Use propose_family_transfer with source_trial_id, a different catboost/lightgbm/xgboost family, a complete new params object, reason and grounded evidence_claims. The executor preserves features, history/residual baseline, target transform, cleaning, weights and verified generated code. It does not copy source iteration counts or family-specific parameters.",
                "The transfer keeps source ancestry but inherits no quality approval. Family-specific preprocessing can differ. Inspect its measured result, compare the whole recipe on matched secondary splits and retain negative feedback; generated code still needs its own exact-recipe ablation.",
                "Inspect temporal_history_diagnostics for each fitted window: available earlier history, cold/warm support and group errors. Earlier-window deterioration is real evidence; support differences do not authorize skipping the guard or claiming a future-period improvement.",
                "Reserve time for the new model, paired checks, feedback and full refit. Do not force a family, ensemble or TabM into the final output when its own checks fail.",
            ], "tools": ["propose_family_transfer", "inspect_trial", "validate_recipe_pair"]})
            cards.append({"id": "explicit_ensemble_hypothesis", "procedure": [
                "Choose two to five successful ordinary primary models with complementary measured errors. inspect_ensemble compares their aligned cached validation predictions under your fixed positive weights (equal if omitted), with residual/probability correlations and utility gain. This is adaptive primary evidence, not OOF training data or independent confirmation; it never optimizes weights or trains a model.",
                "propose_blend uses fixed positive weights by default, or weight_mode=oof with those weights as seeds and folds=2..4(default3). propose_stack uses folds=2..4 and ridge/logistic meta. Learned blend weights and the meta learner must train on complete train-only OOF predictions, never training or validation predictions. Use only observed member_ids, never arbitrary recipes, recursive ensembles or downloads. These tools queue an atomic hypothesis for normal primary/secondary/confirmation/refit guards.",
                "A learned blend fits convex weights for the declared metric; a stack fits its meta learner. Both use inner out-of-fold predictions from training rows only, never training predictions or primary validation predictions. Seed weights are not the learned weights; read actual OOF optimization metadata and do not claim the OOF training score as independent confirmation. All requested folds, row/class axes and group/time safeguards must pass; incomplete OOF is failure, not a partial stack. Each fold fits preprocessing, cleaning and supervised history only on its own training rows. Generated-code and conditional-domain-weight members are currently unsupported for OOF blending and stacking; fixed blends can reuse their verified representations.",
                "Account for roughly members*(folds+1) base fits per OOF blend or stack, plus weight/meta fitting, and repeat nested OOF inside every secondary validation, confirmation and full refit. A fixed blend retrains each member once. Reserve sufficient wall time; do not treat a stack as one cheap estimator or assume outer validation is an OOF fold.",
                "A proposal returns candidate_queued, not a gain. Read its later real primary-fit result, then validate the whole atomic ensemble against the observed parent on matched secondary folds; confirmation and publication guards still apply. A fixed-weight or OOF hypothesis is not a guaranteed improvement. Preserve negative evidence and never tune against outer targets.",
            ], "tools": ["inspect_ensemble", "propose_blend", "propose_stack", "validate_recipe_pair"]})
            cards.append({"id": "training_row_cleaning", "procedure": [
                "Start with inspect_data and inspect_errors on an existing parent. A long feature tail, rare category or large residual is not evidence of a bad row; legitimate extremes may dominate the task loss. State a falsifiable reason before changing training rows.",
                "Use the optional candidate cleaning object only on training X: method=iqr, mad or isolation_forest; action=downweight or drop. Never remove validation/test rows or fit the detector on them. Keep max_fraction at most0.10 and inspect actual affected rows, retained support and min_per_class safeguards; labels may veto unsafe removal, never choose the detector's outliers.",
                "Prefer a small downweighting hypothesis when corruption is uncertain; compare it against cleaning=none with the exact parent model, features, seed, split and untouched validation rows. Dropping rows, loss changes and model-family changes are separate experiments.",
                "Inspect training_cleaning metadata: selected columns, thresholds, affected counts, fallback reason and retained rows. A request that hit a safeguard or changed zero rows did not test the intended intervention. Numeric tails and category-frequency rarity are training-only signals, not verified errors.",
                "If primary gain survives tail/rare-class diagnostics, compare the exact cleaned and uncleaned recipes with validate_recipe_pair on matched group/time folds. Require all requested folds, retain negative results and account for detector time and final-refit cleaning; do not tune against outer labels.",
            ], "tools": ["inspect_data", "inspect_errors", "inspect_trial", "validate_recipe_pair", "cleaning"]})
            classification = task.get("task_type") == "classification"
            cards.append({"id": "model_family_comparison", "procedure": [
                "Inspect distributions and the existing parent's errors before choosing a family. Compare a measured tree/linear anchor with one different inductive assumption on the same validation rows; preserve its features, cleaning, target transform and weighting unless a documented family constraint requires a separate stated change.",
                ("Candidate family=gaussian_nb models class-conditional Gaussian features with conditional independence; correlated features and skewed tails can violate it. family=knn assumes useful local distances; irrelevant dimensions can destroy neighborhoods. family=linear_svm tests a regularized linear margin. Its normalized sigmoid/softmax margins are not calibrated probabilities, so inspect probability loss separately from Macro-F1."
                 if classification else "For regression, family=knn tests local smoothness and family=linear_svm uses LinearSVR for a regularized linear relationship. Tail extrapolation and irrelevant distance dimensions can break kNN. GaussianNB and multiclass decomposition are unavailable for regression; retain original-scale RMSE and any parent target transform."),
                "These classical backends fit numeric median imputation and standard scaling, plus categorical one-hot encoding, on training X only. Inspect classical_preprocessing and actual encoded dimension; never claim the backend uses unscaled distances or silently change the validation representation. Scaling is essential for interpreting distance and regularization choices.",
                ("For gaussian_nb or linear_svm classification, params.multiclass_strategy accepts native, ovr or ovo. Explicit OvR requests K binary problems and OvO K*(K-1)/2; count base_model_fits and binary_problems separately, including native LinearSVC's internal OvR. The current caps are32 classes and45 OvO models; do not assume one outer trial costs one binary fit. Normalized binary probability votes remain uncalibrated and a timed-out partial decomposition cannot be published."
                 if classification else "Only native regression is supported; do not request ovr/ovo or a classification probability output. Inspect the actual fitted model, convergence warnings and resource-cap failures, not only the requested family name."),
                "Keep family comparisons separate from parameter tuning. Validate a promising exact recipe against its measured parent with paired CV, inspect per-fold mean/minimum/standard deviation and total elapsed cost, and preserve failures and negative outcomes. A different family is an experiment, not a guaranteed ensemble improvement.",
            ], "tools": ["inspect_data", "inspect_errors", "inspect_trial", "validate_recipe_pair", "family", "params"]})
    for card in cards:
        card["sha256"] = hashlib.sha256(json.dumps(card, sort_keys=True).encode()).hexdigest()
    return cards


def experiment_ledger(history: list[dict]) -> dict:
    """Bounded memory over the entire run, with explicit omissions and retrieval.

    Keep the best example of each family, and adverse parent/child results even
    after they disappear from recent context. The full journal remains on disk;
    inspect_trial can retrieve any real trial by its ID.
    """
    indexed = {r.get("trial_id"): r for r in history if r.get("trial_id")}
    families, negative, failed = {}, [], []
    for record in history:
        candidate = record.get("candidate", {})
        family = candidate.get("family", "unknown")
        utility = record.get("utility")
        if record.get("status") != "ok" or not isinstance(utility, (int, float)) or not math.isfinite(utility):
            failed.append({"trial_id": record.get("trial_id"), "family": family,
                           "failure": (record.get("failure") or {}).get("category", record.get("status"))})
            continue
        row = {"trial_id": record["trial_id"], "family": family, "score": record.get("score"),
               "utility": utility, "semantic_fingerprint": record.get("semantic_fingerprint")}
        if candidate.get("feature_code"):
            row["feature_code_sha256"] = hashlib.sha256(candidate["feature_code"].encode()).hexdigest()
        if family not in families or utility > families[family]["utility"]:
            families[family] = row
        parent = indexed.get(candidate.get("parent_id"), {})
        prior = parent.get("utility")
        if isinstance(prior, (int, float)) and math.isfinite(prior) and utility <= prior:
            diff = record.get("effective_parent_diff") or {}
            negative.append({"trial_id": record["trial_id"], "parent_id": parent.get("trial_id"),
                             "utility_delta": utility - prior,
                             "hypothesis": str(candidate.get("hypothesis", ""))[:150],
                             "effective_diff": str(diff)[:220]})
    return {"scope": "all attempted trials in this run, summarized; no cross-task learned weights",
            "total_trials": len(history), "family_count": len(families),
            "adverse_comparisons_total": len(negative), "failures_total": len(failed),
            "best_by_family": list(families.values())[:10],
            "adverse_parent_comparisons": negative[-4:], "failed_trials": failed[-2:],
            "omitted_adverse_comparisons": max(0, len(negative) - 4),
            "omitted_failures": max(0, len(failed) - 2),
            "retrieval": "inspect_trial returns the exact saved recipe/outcome for an observed trial_id"}


def validate_research_action(raw: dict, history: list[dict], *, task_type: str | None = None) -> dict:
    """Only read existing records or compare two already trained recipes."""
    if not isinstance(raw, dict):
        raise ValueError("A research action must be an object")
    tool = raw.get("tool")
    from frankenml_ensemble_tools import ENSEMBLE_TOOLS, validate_ensemble_action
    if tool in ENSEMBLE_TOOLS:
        return validate_ensemble_action(raw, history, task_type)
    if tool == "propose_family_transfer":
        from frankenml_transfer_tools import validate_family_transfer_action
        return validate_family_transfer_action(raw, history, task_type)
    if tool not in {"inspect_trial", "validate_recipe_pair", "inspect_data", "inspect_errors", "ablate_feature_code"}:
        raise ValueError("Unsupported research tool")
    if not toolkit_enabled() and tool not in {"inspect_trial", "validate_recipe_pair"}:
        raise ValueError("The research toolkit is disabled in this comparison arm")
    indexed = {r.get("trial_id"): r for r in history}
    trial_id = raw.get("trial_id")
    if not (tool == "inspect_data" and trial_id is None) and (not isinstance(trial_id, str) or trial_id not in indexed):
        raise ValueError("trial_id must name an existing experiment")
    action = {"tool": tool, "trial_id": trial_id,
              "reason": str(raw.get("reason", ""))[:800],
              "evidence_claims": raw.get("evidence_claims", [])}
    if "folds" in raw:
        count = raw["folds"]
        if tool not in {"validate_recipe_pair", "ablate_feature_code"}:
            raise ValueError("folds applies only to paired validation or code ablation")
        if isinstance(count, bool) or not isinstance(count, int) or not 2 <= count <= 4:
            raise ValueError("folds must be an integer in 2..4")
        # Absence remains distinct from an explicit two-fold CV request. The
        # engine's canonical action identity includes this field for caching.
        action["folds"] = count
    if tool in {"inspect_data", "inspect_errors"}:
        columns = raw.get("columns")
        if (not isinstance(columns, list) or not 1 <= len(columns) <= 3
                or any(not isinstance(c, str) or not 1 <= len(c) <= 240 for c in columns)
                or len(set(columns)) != len(columns)):
            raise ValueError("Inspect one to three distinct feature columns")
        action["columns"] = list(columns)
    if tool == "inspect_trial":
        for key, default, minimum, maximum in (("code_start_line", 1, 1, 10000), ("code_start_column", 0, 0, 16000)):
            value = raw.get(key, default)
            if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
                raise ValueError(key + " must be an integer within the supported source page")
            if key in raw:
                action[key] = value
    if tool in {"inspect_errors", "ablate_feature_code"} and indexed[trial_id].get("status") != "ok":
        raise ValueError("This tool requires a successfully trained recipe")
    if tool == "ablate_feature_code" and not (indexed[trial_id].get("candidate") or {}).get("feature_code"):
        raise ValueError("The requested recipe has no generated feature code to ablate")
    if "acceptance_criterion" in raw:
        criterion = raw["acceptance_criterion"]
        if tool not in {"validate_recipe_pair", "ablate_feature_code"}:
            raise ValueError("An acceptance criterion applies only to paired validation")
        if (not isinstance(criterion, dict) or set(criterion) != {"minimum_utility_gain", "require_all_folds"}
                or isinstance(criterion["minimum_utility_gain"], bool)
                or not isinstance(criterion["minimum_utility_gain"], (int, float))
                or not math.isfinite(criterion["minimum_utility_gain"])
                or not isinstance(criterion["require_all_folds"], bool)):
            raise ValueError("Acceptance requires a finite utility threshold and Boolean require_all_folds")
        action["acceptance_criterion"] = dict(criterion)
    if tool == "validate_recipe_pair":
        baseline = raw.get("baseline_trial_id")
        if not isinstance(baseline, str) or baseline not in indexed or baseline == trial_id:
            raise ValueError("baseline_trial_id must name a distinct existing experiment")
        if any(indexed[k].get("status") != "ok" for k in (trial_id, baseline)):
            raise ValueError("Validation requires two successfully trained recipes")
        action["baseline_trial_id"] = baseline
    return action
