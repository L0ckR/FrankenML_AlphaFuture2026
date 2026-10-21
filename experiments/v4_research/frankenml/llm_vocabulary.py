"""Compact, data-independent vocabulary for the existing experiment executor.

This is prompt documentation, not a replacement for candidate validation.  It
describes the end-to-end search interface, which is narrower than models.py.
No model is trained, no data are read and no provider is contacted here.
"""
from __future__ import annotations


def experiment_vocabulary() -> dict:
    """Return a fresh JSON-compatible description of executable proposals.

    Importing the search allowlist here keeps family/parameter names current
    without adding an import-time dependency from search back to its prompts.
    Numerical intervals describe values to propose; the executor can clamp
    numbers to these limits. Feature settings with no clamp are marked as such.
    """
    from .search import PARAMS

    return {
        "schema_version": 1,
        "candidate_contract": {
            "required": ["family", "params", "features", "hypothesis"],
            "optional": ["target_transform", "class_weight_power", "parent_id", "reference_ids", "feature_request", "feature_code_sha256"],
            "target_transform": "'none'|'log1p'; log1p requires nonnegative regression targets and is scored after inversion. signed_log1p is not a search option.",
            "class_weight_power": "number 0..1; classification training only, validation remains unweighted",
            "parent_id": "observed trial_id or null; reference_ids is a list of observed trial IDs",
            "change": "Reuse the complete parent candidate and change one component. Supply params/features explicitly; parent_id alone does not inherit settings. Exact code reuse requires feature_code_sha256.",
            "feature_request": "Top-level string requesting novel row-wise code, not fitting. State input columns, formula, output names, missing/zero handling; preserve originals. A new request must omit the parent's stale feature_code and feature_code_sha256.",
            "feature_code_sha256": "Copy the visible 64-character SHA256 together with its exact observed parent_id to reuse that parent's complete code bytes. Unknown/mismatching references are rejected; no model params/features are inherited. Omit this field when requesting new code.",
        },
        "model_parameters": {
            "by_family": {family: sorted(names) for family, names in sorted(PARAMS.items())},
            "types_and_limits": {
                "iterations": "int 20..6000",
                "n_estimators": "int 20..6000; ExtraTrees max 1200",
                "max_iter": "int 20..6000; linear max 1200",
                "depth": "int 2..10",
                "max_depth": "int 2..10 or null; ExtraTrees max 12. Negative values are clamped to 2, not unlimited.",
                "learning_rate": "number 0.008..0.35",
                "num_leaves": "int 7..255",
                "max_leaves": "int 4..1024",
                "max_leaf_nodes": "int 4..255",
                "min_child_samples": "int 1..10000",
                "min_data_in_leaf": "int 1..10000",
                "min_child_weight": "number 0..1000",
                "min_samples_leaf": "int 1..10000; ExtraTrees also accepts fraction 0.00001..0.5",
                "min_samples_split": "int 2..10000 or fraction 0.00001..0.5",
                "l2_leaf_reg": "number 0..1000",
                "reg_alpha": "number 0..1000",
                "reg_lambda": "number 0..1000",
                "l2_regularization": "number 0..1000",
                "path_smooth": "number 0..1000",
                "gamma": "number 0..1000",
                "random_strength": "number 0..100",
                "bagging_temperature": "number 0..100; CatBoost Bayesian bootstrap only",
                "border_count": "int 16..255",
                "max_bin": "int 16..512",
                "max_bins": "int 16..255",
                "rsm": "number 0.1..1",
                "subsample": "number 0.1..1",
                "subsample_freq": "int 0..20; LightGBM subsampling needs a positive frequency",
                "colsample_bytree": "number 0.1..1",
                "max_features": "ExtraTrees: fraction 0.05..1, int 2..10000, 'sqrt', 'log2', or null",
                "max_samples": "fraction 0.05..1, int 2..10000000, or null; only with bootstrap=true",
                "bootstrap": "boolean",
                "extra_trees": "boolean; LightGBM mode",
                "bootstrap_type": "CatBoost: 'Bayesian'|'Bernoulli'|'MVS'|'No'; subsample is removed for Bayesian",
                "grow_policy": "CatBoost: 'SymmetricTree'|'Depthwise'|'Lossguide'; XGBoost: 'depthwise'|'lossguide'",
                "C": "number 0.00001..100000; linear classification",
                "alpha": "number 0.000001..1000000; linear regression",
            },
            "rules": [
                "Use only names listed for that family. No metric/objective/device/thread/path/callback settings.",
                "Do not request backend-only cat_smooth, cat_l2, one_hot_max_size, early_stopping_rounds, best_iteration, solver, penalty or signed_log1p: search removes/overrides them.",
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
            "selected_columns": "list[str] OR null, default null=all; applied after generated code and temporal history, so a raw-only list drops new columns",
            "onehot_min_frequency": "int >=1, default 2; linear models only",
            "onehot_max_categories": "int 8..1024, default 256; linear models only",
            "temporal_history": "null/false OR {time_column:str,keys:list[list[str]],smoothing:number}; regression only; 1..3 keys, each 2..5 distinct existing columns excluding time; smoothing 0..10000, default 5",
        },
        "feature_aliases": {
            "frequency": "frequency_encoding",
            "numeric_row_aggregates": "row_aggregates",
            "log_skewed": "log_skew",
            "rare_min_count": "min_category_count",
            "numeric_interactions": "pairwise",
        },
        "feature_rules": [
            "Use canonical names. Unknown feature keys currently have no effect. Boolean toggles need true/false, never 'false', 0/1, or {enabled:false}; dictionaries can accidentally enable a flag.",
            "Keep numeric settings separate: numeric_coercion=true plus numeric_coercion_threshold=0.98, not numeric_coercion={threshold:0.98}. There is no features.numeric object.",
            "Explicit pairwise must be a LIST of objects. A bare {left,right,op} object is interpreted as generic selection and ignores those column names.",
            "Pairwise ops: ratio, product, difference, sum, min, max. Generic top_n is int 2..16 (default 4), ops defaults to ['ratio','product']; rank is target-free completeness/cardinality, not importance.",
            "Categorical crosses require categorical inputs; numeric-coded categories may need numeric_coercion=false. Fitted frequencies, rare levels, scales and categories use train only.",
            "Temporal history is a trusted supervised feature, not feature_request code: every row uses only training labels at strictly earlier times. Keep its time/key columns available.",
            "Use schema-derived column names, not the placeholder names below. Do not propose target encoding, global normalization, PCA or rolling/group features in row-wise code.",
        ],
        "structured_examples": {
            "pairwise_explicit": {"pairwise": [{"left": "numeric_a", "right": "numeric_b", "op": "ratio"}]},
            "pairwise_generic": {"pairwise": {"top_n": 4, "ops": ["difference", "product"]}},
            "category_cross": {"category_interactions": [["category_a", "category_b"]]},
            "named_log": {"log_skew": ["nonnegative_numeric"]},
            "temporal_history": {"temporal_history": {"time_column": "observation_time", "keys": [["entity_descriptor", "stable_measure"]], "smoothing": 5.0}},
        },
        "feature_code_contract": {
            "output": "Return exactly {\"feature_code\":\"complete Python source\"}; no candidate/candidates wrapper or prose.",
            "api": "Exactly one top-level def transform(X), no other arguments/defaults/decorators; copy X, preserve each input's row count/order/index, and use the same output columns/order on every split.",
            "inputs": "Only feature X; no y, fit state, validation errors, files, environment or network. Each row depends only on that row and literal constants.",
            "allowed": "Import only pandas, numpy, math. Vectorized numeric/string/datetime operations; explicit row reductions axis=1. np.minimum/np.maximum are valid elementwise operations.",
            "blocked": "No groupby, value_counts, unique, rank, qcut, cut, rolling, shift, merge, join, ffill/bfill or cross-row statistics. Methods mean/median/min/max/sum/std/var/count/nunique/quantile require literal axis=1.",
            "limits": "Keep code below 16000 characters and <=24 added columns for a small pilot. Executor caps columns/45-second transform time and checks reordered row subsets.",
            "serialization": "JSON transport does not preserve pandas Categorical/date dtypes. Return explicit numeric date parts; to keep numeric codes categorical, prefix strings or set numeric_coercion=false.",
            "confirmation": "Applied to a trained model requires record.feature_applied and record.training_completed. feature_executed means a fresh successful transform; feature_cached means reused transformed frames. These flags concern generated Python only, not built-in feature toggles. A request/hash alone does not prove application or numerical change.",
        },
    }
