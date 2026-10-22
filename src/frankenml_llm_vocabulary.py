"""Compact, data-independent vocabulary for the existing experiment executor.

This is prompt documentation, not a replacement for candidate validation.  It
describes the end-to-end search interface, which is narrower than models.py.
No model is trained, no data are read and no provider is contacted here.
"""
from __future__ import annotations
import os


def experiment_vocabulary() -> dict:
    """Return a fresh JSON-compatible description of executable proposals.

    Importing the search allowlist here keeps family/parameter names current
    without adding an import-time dependency from search back to its prompts.
    Numerical intervals describe values to propose; the executor can clamp
    numbers to these limits. Feature settings with no clamp are marked as such.
    """
    from frankenml_search import PARAMS

    vocabulary = {
        "schema_version": 7,
        "task_routes": {
            "classification_regression": "Existing tree/linear families; use text_linear when profile.text_columns is nonempty. Word-only and word+character models can complement trees on structured features.",
            "clustering": "kmeans|minibatch_kmeans|gaussian_mixture. Respect declared n_clusters; compare assignments in the SAME original train-fitted evaluation geometry. Do not average cluster IDs or use a missing target.",
            "anomaly_detection": "LLM can propose isolation_forest|lof|ecod|anomaly_ensemble and new row-wise features after fixed baselines. Use measured score distributions, feature contrasts and noise sensitivity. NO observed ROC AUC/AP or ground-truth false positives exist. Final exploration is capped at 25% weight beside a fixed anchor, subject to nondegeneracy and stability, not synthetic AUC selection.",
            "ranking": "lightgbm_ranker|catboost_ranker. Query groups are transport metadata, never features. Validation holds out whole queries; the exact declared NDCG cutoff/gains govern scoring. Predictions are group-normalized for final blending.",
        },
        "research_tools": {
            "inspect_trial": "Retrieve any existing trial by trial_id, including exact recipe, inherited feature-code SHA and measured outcome; no training.",
            "validate_recipe_pair": "Supervised classification/regression only. Compare trial_id and baseline_trial_id recipes on up to two trusted secondary splits inside primary training rows. Same fold hashes for both, no outer labels. It consumes fit budget; results are adaptive diagnostics, not OOF or independent confirmation; not added to the ensemble.",
            "response": "Return research_actions:[{tool,trial_id,baseline_trial_id?,reason,evidence_claims}] instead of candidates for one tool call. Read its research_results in the next turn.",
        },
        "research_principles": [
            "Use effective_config rather than missing keys as evidence of active defaults. Semantic duplicates are rejected before fitting. Inspect effective_parent_diff and recent rejection feedback.",
            "Use observed_facts with evidence_claims to cite verified scalar outcomes; an accurate cited observation does not prove a causal hypothesis. residual=prediction-target; positive means overprediction. API errors, AST errors, worker failures and measured quality declines are different events.",
            "Ranking proposals are searched on query validation and face ONE final comparison on separate reserved queries against a clean initial baseline. You cannot see or optimize reserved confirmation labels, metrics, blends or thresholds.",
            "Use diverse families and complementary representations before repeatedly tuning one family. Combine only predictions on identical validation rows; reserve full refit budget.",
            "For text tables test train-fitted sparse word/character TF-IDF plus numeric/category columns. Never learn vocabulary/IDF on validation or test; bound vocabulary, document length and sparse matrix size.",
            "For RMSLE compare log1p target training on nonnegative labels; selection is on original-scale predictions and the original metric.",
            "Published SOTA and Kaggle leaderboard scores are not comparable across different data/splits/budgets. Use them for hypotheses, never as fabricated observed scores.",
            "Pretrained foundation models or transformers require compatible dependencies, weights and compute. They are not silently downloaded or treated as equivalent to CPU linear/tree models.",
        ],
        "candidate_contract": {
            "required": ["family", "params", "features", "hypothesis"],
            "optional": ["target_transform", "class_weight_power", "parent_id", "reference_ids", "feature_request", "feature_code_sha256", "evidence_claims"],
            "target_transform": "'none'|'log1p'|'signed_log1p'; regression only, scored after inversion. log1p requires nonnegative training targets; signed_log1p also supports negative targets. Historical residual baselines require 'none'.",
            "class_weight_power": "number 0..1; classification training only, validation remains unweighted",
            "parent_id": "observed trial_id or null; reference_ids is a list of observed trial IDs",
            "change": "Prefer parent_id plus overrides to copy an exact successful parent and change one component; params/features merge recursively and lists replace. Alternatively supply a complete candidate: parent_id alone does not inherit settings; exact code reuse then requires feature_code_sha256.",
            "overrides": "Alternative candidate form {parent_id,overrides,hypothesis,evidence_claims}. Null is literal null; deletion is exactly {\"$delete\":true}, with Boolean true. Deleting feature_code_sha256 or feature_code atomically removes executable source, hash and inherited stale feature_request. Deleting absent code is rejected. Do not combine code deletion with a new request, replacement source or reference; request replacement code separately without a delete marker.",
            "remove_generated_code_example": {"parent_id": "observed_successful_trial", "overrides": {"feature_code_sha256": {"$delete": True}}, "hypothesis": "Test the same model without its generated code", "evidence_claims": []},
            "evidence_claims": "When verified_evidence_v1 is active, include at least one {fact_id,value} copied exactly from observed_facts. Unknown or contradicted numerical claims reject the proposal. Hypothesis prose remains a conjecture.",
            "feature_request": "Top-level string requesting novel row-wise code, not fitting. State input columns, formula, output names, missing/zero handling; preserve originals. A new request must omit the parent's stale feature_code and feature_code_sha256.",
            "feature_code_sha256": "Copy the visible 64-character SHA256 together with its exact observed parent_id to reuse that parent's complete code bytes. Unknown/mismatching references are rejected; no model params/features are inherited. Omit this field when requesting new code.",
        },
        "model_parameters": {
            "by_family": {family: sorted(names) for family, names in sorted(PARAMS.items())},
            "types_and_limits": {
                "iterations": "int 20..6000",
                "n_estimators": "int 20..6000; ExtraTrees max 1200",
                "max_iter": "int 20..6000",
                "depth": "int 2..10",
                "max_depth": "int 2..12; ExtraTrees 2..32. null or nonpositive means unlimited for LightGBM/ExtraTrees/HistGB; XGBoost uses its default depth 6 for null or nonpositive values.",
                "learning_rate": "number 0.003..0.5",
                "num_leaves": "int 4..1024",
                "max_leaves": "int 4..1024",
                "max_leaf_nodes": "int 4..255",
                "min_child_samples": "int 1..10000",
                "min_data_in_leaf": "int 1..10000",
                "min_child_weight": "number 0..1000",
                "min_samples_leaf": "integer count 1..10000; ExtraTrees also accepts float fractions in (0,1), clamped to 0.00001..0.5. Float 1.0 is invalid. HistGB accepts integer counts only.",
                "min_samples_split": "ExtraTrees: integer count 2..10000 or float fraction 0.00001..1.0; float 1.0 requires all training rows for a split, integer 2 requires two rows.",
                "l2_leaf_reg": "number 0..1000",
                "reg_alpha": "number 0..1000",
                "reg_lambda": "number 0..1000",
                "l2_regularization": "number 0..1000",
                "path_smooth": "number 0..1000",
                "min_split_gain": "number 0..1000",
                "cat_smooth": "number 0..1000; LightGBM categorical smoothing",
                "cat_l2": "number 0..1000; LightGBM categorical regularization",
                "gamma": "number 0..1000",
                "random_strength": "number 0..100",
                "model_size_reg": "number 0..100; CatBoost",
                "bagging_temperature": "number 0..100; CatBoost Bayesian bootstrap only",
                "border_count": "int 16..255",
                "max_bin": "int 16..512",
                "max_bins": "int 16..255",
                "min_data_in_bin": "int 1..1000; LightGBM",
                "one_hot_max_size": "int 2..255; CatBoost",
                "max_cat_to_onehot": "int 1..255; LightGBM/XGBoost",
                "max_cat_threshold": "int 4..256; LightGBM/XGBoost",
                "leaf_estimation_iterations": "int 1..20; CatBoost",
                "early_stopping_rounds": "int 10..500; validation metric stays unweighted; does not override the worker deadline",
                "best_iteration": "int 1..6000; observed iteration COUNT for refitting, not a zero-based index. Executor normally supplies this; it overrides iterations/n_estimators/max_iter for supported tree families.",
                "rsm": "number 0.1..1",
                "subsample": "number 0.1..1",
                "subsample_freq": "int 0..20; LightGBM subsampling needs a positive frequency",
                "colsample_bytree": "number 0.1..1",
                "colsample_bylevel": "number 0.1..1; XGBoost",
                "max_features": "ExtraTrees: float fraction 0.05..1.0, integer count 1..10000, 'sqrt', 'log2', or null; integer 1 means one feature, float 1.0 means ALL features. HistGB/IsolationForest/anomaly_ensemble: fraction 0.05..1 only, converted to float; either 1 or 1.0 means ALL features.",
                "max_samples": "ExtraTrees: float fraction 0.05..1.0, integer count 1..10000000, or null, only with bootstrap=true; integer 1 means one sampled row, float 1.0 means the full training-row count. IsolationForest/anomaly_ensemble: 'auto' or integer 2..100000 independently of bootstrap; capped to training rows; 'auto' is min(256, n_train).",
                "bootstrap": "boolean",
                "extra_trees": "boolean; LightGBM mode",
                "linear_tree": "boolean; advanced LightGBM option, can substantially increase memory and fit time",
                "criterion": "ExtraTrees classification: 'gini'|'entropy'|'log_loss'; regression: 'squared_error'|'absolute_error'|'friedman_mse'|'poisson' (poisson requires nonnegative targets with positive sum)",
                "bootstrap_type": "CatBoost: 'Bayesian'|'Bernoulli'|'MVS'|'No'; subsample is removed for Bayesian",
                "grow_policy": "CatBoost: 'SymmetricTree'|'Depthwise'|'Lossguide'; XGBoost: 'depthwise'|'lossguide'",
                "C": "number 0.00001..100000; linear classification",
                "alpha": "number 0.000001..1000000; linear regression",
                "tol": "number 0.00000001..0.1; linear convergence tolerance",
                "solver": "linear classification: 'saga'|'lbfgs'|'liblinear'; regression: 'lsqr'|'sparse_cg'|'auto'. Incompatible task solvers revert to saga/lsqr.",
                "penalty": "linear classification: 'l1'|'l2'|'elasticnet'|null; elasticnet and l1+lbfgs switch to saga; liblinear supports l1/l2 only",
                "l1_ratio": "number 0..1; linear elasticnet only, default 0.5; removed for other penalties",
                "residual_loss": "LightGBM only: 'squared' (default)|'fair'. fair requires regression, metric='rmse', target_transform='none', and temporal_history.residual_baseline='mean' or 'last_mean'. Fair scale is computed only from training residuals; early stopping and selection still use raw RMSE.",
                "n_clusters": "int 2..256; declared task cluster count has priority; otherwise compare candidate counts on the same inner geometry",
                "n_init": "int 1..20 for clustering restarts",
                "batch_size": "int 64..8192 for minibatch kmeans",
                "covariance_type": "gaussian_mixture: 'diag'|'full'|'tied'|'spherical'",
                "reg_covar": "positive covariance regularization, 0.00000001..1",
                "include_lof": "boolean; anomaly ensemble fixed optional local-neighbor component, not selected with unavailable labels",
                "n_neighbors": "int 5..100 for LOF; capped below training row count",
                "p": "LOF Minkowski distance exponent: integer 1 or 2, default 2",
                "objective": "LightGBMRanker only: 'lambdarank' (default) or 'rank_xendcg'; no arbitrary objective is executable",
                "lambdarank_truncation_level": "LightGBM LambdaRank: integer 1..10000, default NDCG cutoff+3; ignored for rank_xendcg",
                "lambdarank_norm": "LightGBM LambdaRank: boolean, default true; ignored for rank_xendcg",
            },
            "rules": [
                "Use only names listed for that family. No metric/device/thread/path/callback settings. Objective is restricted to the two declared LightGBMRanker options.",
                "Only allowlisted controls are executable. Worker threads, memory, deadline, metric and objective remain executor-controlled; residual_loss='fair' is the restricted historical-residual option described above, not an arbitrary objective override.",
                "Counts are caps, not guaranteed work: early stopping or the worker deadline can stop training sooner. Keep new trials within the supplied remaining budget; best_iteration is intended for refitting an observed model.",
                "Linear classification is logistic regression (C); regression is Ridge (alpha). Family changes must use the new family's complete parameter dictionary.",
            ],
        },
        "features": {
            "frequency_encoding": "boolean, default false; train-only categorical frequencies",
            "missing_count": "boolean, default false; row missing count",
            "missing_indicators": "boolean, default false; numeric columns missing during training",
            "row_aggregates": "boolean, default false; row summaries after train-median/IQR scaling",
            "drop_constant": "boolean, default true",
            "numeric_coercion": "boolean, default true; numeric-looking object strings can become numeric",
            "numeric_coercion_threshold": "number 0..1, default 0.98; fraction parseable, not clamped",
            "parse_datetimes": "boolean, default false; detect plausible date strings using training rows",
            "log_skew": "boolean OR list[str], default false; nonnegative numeric columns only. true chooses by training skew, list requests named columns.",
            "log_skew_threshold": "finite number, default 1.0; used for automatic log selection, not clamped",
            "max_log_features": "int 0..128, default 24",
            "max_categories": "int 8..16384, default 4096; HistGB further caps vocabulary to its max_bins",
            "min_category_count": "int >=1, default 1; rarer training categories share a rare level",
            "category_interactions": "boolean OR list of two-column pairs, default false; actual categorical columns only, subject to cardinality cap",
            "max_category_interactions": "int 0..24, default 6",
            "interaction_max_cardinality": "int 16..65536, default 4096; product of the two training cardinalities",
            "pairwise": "boolean OR generic {top_n,ops} object OR list of {left,right,op}; numeric inputs only, default []",
            "max_pairwise_features": "int 0..64, default 12",
            "drop_columns": "list[str], default []; names from current schema",
            "selected_columns": "list[str] OR null, default null=all; applied after generated code and temporal history, so a raw-only list drops those new columns. For fitted_transforms this selects available SOURCE columns; configured transform outputs are then appended deterministically. All requested transform inputs must remain selected and not dropped.",
            "fitted_transforms": "null/{} (off) OR {numeric:list,groups:list}, opt-in for catboost/lightgbm/xgboost/extra_trees/histgb/linear and the two rankers ONLY; unsupported for text_linear and clustering/anomaly families. numeric: <=8 {column:str,kind:'quantile_normal'|'quantile_uniform',n_quantiles?:int2..256(default128)} OR {column:str,kind:'winsorize',lower?:number0..1(default0.01),upper?:number0..1(default0.99),lower<upper}. groups: <=4 {by:list[str] length1..2,columns:list[str] length1..8,statistics?:subset of ['mean','std','count','deviation'](default all)}. Numeric columns require real numeric dtype, not numeric-looking text or bool. Max24 outputs, 10000 learned keys/group and 10000 deterministic quantile-fit rows; cap violations/unknown fields/duplicates fail. State fits training X only; originals kept; missing keys get a separate bucket, unseen groups count0/momentsNaN; group std ddof0 includes training row X itself. No y/history encoding. Quantiles saturate outside train support and can hurt extrapolation; test one component with matched validation before combining.",
            "onehot_min_frequency": "int >=1, default 2; linear models only",
            "onehot_max_categories": "int 8..1024, default 256; linear models only",
            "temporal_history": "null/false OR {time_column:str,keys:list[list[str]],smoothing:number,residual_baseline?:str}; regression only; 1..3 keys, each 2..5 distinct existing columns excluding time; smoothing 0..10000, default 5. Optional residual_baseline='mean'|'last_mean' trains residuals from the first key and adds the past-only baseline back; requires raw rmse/mae and target_transform='none'. Optional lag_columns=list[str]|'auto' adds previous-period numeric value/change/relative-change/missing; auto ranks only fit-training Spearman, lag_max_columns=1..4. include_time_gap and include_target_trend are separate booleans, default false; trend uses the two strictly earlier entity targets. Relative scales fit training only. Cold histories yield missing new numeric values. Compare these options separately and across earlier windows; combinations can worsen transfer.",
            "domain_weighting": "'none'|'conditional', default 'none'; classification only. Conditional weighting uses a bounded feature-only source/target discriminator and unlabeled test features; training-class means are normalized to one before combining with class_weight_power. Validation remains unweighted; weak shift, insufficient data or budget use uniform domain weights.",
            "text_columns": "list[str] for text_linear; defaults to dictionary declarations or train-only detection; [] explicitly disables text",
            "text_char_ngrams": "boolean, default false; add sparse character-within-word 3..5 grams to word 1..2 grams",
            "text_max_features": "bounded word vocabulary for text_linear, default 40000; fitted on train only",
            "text_char_max_features": "bounded character vocabulary for text_linear, default 30000; fitted on train only",
            "text_min_df": "minimum document count for a text n-gram, default 2; train only; explicitly setting 2 does not change the default",
            "text_max_chars": "maximum characters retained per text row, bounded by executor",
            "scaling": "unsupervised model feature geometry: 'standard'|'robust'; does not change the fixed clustering evaluation geometry",
            "log1p": "boolean for unsupervised model features; apply only to numeric columns nonnegative in training",
        },
        "feature_aliases": {
            "frequency": "frequency_encoding",
            "numeric_row_aggregates": "row_aggregates",
            "log_skewed": "log_skew",
            "rare_min_count": "min_category_count",
            "numeric_interactions": "pairwise",
        },
        "feature_rules": [
            "For clustering and anomaly families the ONLY built-in feature controls are scaling and log1p. row_aggregates/frequency_encoding/etc belong to supervised/ranking builders. Other unsupervised transforms require validated row-wise feature_code, never unsupported built-in keys.",
            "Use canonical names. Unknown feature keys currently have no effect. Boolean toggles need true/false, never 'false', 0/1, or {enabled:false}; dictionaries can accidentally enable a flag.",
            "Keep numeric settings separate: numeric_coercion=true plus numeric_coercion_threshold=0.98, not numeric_coercion={threshold:0.98}. There is no features.numeric object.",
            "Explicit pairwise must be a LIST of objects. A bare {left,right,op} object is interpreted as generic selection and ignores those column names.",
            "Pairwise ops: ratio, product, difference, sum, min, max. Generic top_n is int 2..16 (default 4), ops defaults to ['ratio','product']; rank is target-free completeness/cardinality, not importance.",
            "Categorical crosses require categorical inputs. Dictionary-declared categories retain categorical semantics even when their values look numeric. Fitted frequencies, rare levels, scales and categories use train only.",
            "Fitted transforms are declarative training-state tools, not row-wise feature_code. No train/test concatenation, target encoding or inference-batch fitting. Group aggregates include training-row X values; singleton/cold groups and temporal changes need explicit validation. Start with one transform and a rejection criterion.",
            "Temporal history is a trusted supervised feature, not feature_request code: every row uses only training labels at strictly earlier times. Keep its time/key columns available.",
            "Domain weighting is a trusted training option, not generated feature code. It may use source/validation/test features but never validation/test labels; a complete-data refit recomputes weights on its training rows. It does not change output columns or class order.",
            "Use schema-derived column names, not the placeholder names below. Do not propose target encoding, global normalization, PCA or rolling/group features in row-wise code.",
        ],
        "structured_examples": {
            "pairwise_explicit": {"pairwise": [{"left": "numeric_a", "right": "numeric_b", "op": "ratio"}]},
            "pairwise_generic": {"pairwise": {"top_n": 4, "ops": ["difference", "product"]}},
            "category_cross": {"category_interactions": [["category_a", "category_b"]]},
            "named_log": {"log_skew": ["nonnegative_numeric"]},
            "fitted_quantile": {"fitted_transforms": {"numeric": [{"column": "numeric_a", "kind": "quantile_normal", "n_quantiles": 128}]}},
            "fitted_group_context": {"fitted_transforms": {"groups": [{"by": ["category_a"], "columns": ["numeric_a"], "statistics": ["mean", "count", "deviation"]}]}},
            "temporal_history": {"temporal_history": {"time_column": "observation_time", "keys": [["entity_descriptor", "stable_measure"]], "smoothing": 5.0}},
            "fair_historical_residual": {"family": "lightgbm", "params": {"residual_loss": "fair"}, "features": {"temporal_history": {"time_column": "observation_time", "keys": [["entity_descriptor", "stable_measure"]], "smoothing": 5.0, "residual_baseline": "last_mean"}}, "target_transform": "none", "hypothesis": "Test robust historical residual fitting; only valid for an RMSE regression task"},
        },
        "feature_code_contract": {
            "output": "Return exactly {\"feature_code\":\"complete Python source\"}; no candidate/candidates wrapper or prose.",
            "api": "Exactly one top-level def transform(X), no other arguments/defaults/decorators; copy X, preserve each input's row count/order/index, and use the same output columns/order on every split.",
            "inputs": "Only feature X; no y, fit state, validation errors, files, environment or network. Each row depends only on that row and literal constants.",
            "allowed": "Import only pandas, numpy, math. Vectorized numeric/string/datetime operations; explicit row reductions axis=1. np.minimum/np.maximum are valid elementwise operations. Series.str.count(pattern) and Series.str.join(separator) operate within each row; their pattern/separator must be a literal or immutable local string constant, never derived from X; flags are literal integers. A literal string may join an inline literal list/tuple of strings; otherwise use a literal regex instead of joining named sequences.",
            "blocked": "No groupby, value_counts, unique, rank, qcut, cut, rolling, shift, merge, DataFrame.join, ffill/bfill or cross-row statistics. Reduction methods mean/median/min/max/sum/std/var/count/nunique/quantile require literal axis=1; Series.str.count is a string operation, not a reduction.",
            "limits": "Keep code below 16000 characters and <=24 added columns for a small pilot. Executor caps columns/45-second transform time and checks reordered row subsets.",
            "serialization": "The executor restores dictionary-declared categories on retained original columns after JSON transport. For new categorical numeric codes use prefixed strings. Return explicit numeric parts for new date features.",
            "confirmation": "Applied to a trained model requires record.feature_applied and record.training_completed. feature_executed means a fresh successful transform; feature_cached means reused transformed frames. These flags concern generated Python only, not built-in feature toggles. A request/hash alone does not prove application or numerical change.",
        },
    }
    if os.environ.get("FRANKEN_LLM_TOOLKIT", "1") != "0":
        vocabulary["research_tools"].update({
            "inspect_trial": "Retrieve existing trial_id recipe/outcome and exact generated-code page. Optional code_start_line (1-based), code_start_column (0-based) continue a truncated source page; source/page SHA accompany exact bytes. No model fitting.",
            "inspect_data": "Inspect 1..3 distinct columns from raw features, or the named trial_id's generated-code + explicit fitted representation. Train/validation/test quantiles, train-defined bins, missingness, KS/TV support differences; text lengths/counts without raw text. Deterministic samples <=4096 per split, feature-only, no test quality. No predictive model is trained; optional transformer fits primary train X only.",
            "inspect_errors": "Supervised trial_id +1..3 columns. Inspect aligned primary validation loss slices in that recipe's input representation. Training-only slice boundaries, minimum support; classification loss=logloss even if primary F1/AUC. Adaptive descriptive evidence, not confirmation or causality.",
            "ablate_feature_code": "Existing successful trial_id with generated code. Compare its whole exact feature program with the same locked recipe minus code on matched secondary training-only folds; consumes fit budget, both sides stay out of ensemble. Unsupported if other explicit settings depend on a removed code column; such failure is not a zero score.",
            "acceptance_criterion": "Optional for validate_recipe_pair/ablate_feature_code: {minimum_utility_gain:finite_number,require_all_folds:boolean}. Strict gain > threshold, every complete fold if true else mean. Missing/failed folds are insufficient_evidence. Freeform reasons are stored, not machine-interpreted.",
            "response": "Return research_actions:[{tool,trial_id?,baseline_trial_id?,columns?,code_start_line?,code_start_column?,acceptance_criterion?,reason,evidence_claims}] instead of candidates for one tool call. Read its research_results and retained negative research_memory next turn.",
        })
        vocabulary["candidate_contract"]["change"] = "Prefer {parent_id:observed_trial,overrides:{only_changed_fields},hypothesis,evidence_claims}; untouched settings and exact code are copied. For a complete candidate supply full params/features, but parent_id alone does not inherit. Verify effective_parent_diff after execution."
    else:
        vocabulary["features"].pop("fitted_transforms", None)
        vocabulary["features"]["selected_columns"] = "list[str] OR null, default null=all; applied after generated code and temporal history, so a raw-only list drops those new columns."
        vocabulary["structured_examples"].pop("fitted_quantile", None)
        vocabulary["structured_examples"].pop("fitted_group_context", None)
        vocabulary["feature_rules"] = [rule for rule in vocabulary["feature_rules"] if not rule.startswith("Fitted transforms are")]
    return vocabulary
