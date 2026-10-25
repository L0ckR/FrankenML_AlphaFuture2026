"""Transfer a measured supervised representation to a different tree family.

This tool creates an untested hypothesis, never an admission decision. It fits
nothing and copies no measured training count or quality verdict. The engine
must execute the usual primary, paired validation, selection and refit path.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os

from frankenml_candidates import ENSEMBLE_BASE_FAMILIES, effective_config, semantic_fingerprint


FAMILY_TRANSFER_TOOLS = frozenset({"propose_family_transfer"})
TRANSFER_FAMILIES = frozenset({"catboost", "lightgbm", "xgboost"})
_REPRESENTATION_KEYS = frozenset({"features", "cleaning", "target_transform",
    "class_weight_power", "max_class_weight", "feature_code", "feature_code_sha256"})
_ACTION_KEYS = frozenset({"tool", "source_trial_id", "family", "params", "reason",
    "evidence_claims", "evidence_audit"})


def _json(value):
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Family transfer requires finite JSON data") from exc


def _source(history, identifier, task_type):
    from frankenml_decisions import execution_validity_issues
    if not isinstance(history, list):
        raise ValueError("Family transfer history must be a list")
    indexed = {}
    for record in history:
        if not isinstance(record, dict):
            raise ValueError("Malformed family transfer history")
        key = record.get("trial_id")
        if key is None:
            continue
        if not isinstance(key, str) or key in indexed:
            raise ValueError("Ambiguous or invalid history trial ID")
        indexed[key] = record
    record = indexed.get(identifier)
    if record is None:
        raise ValueError("Unknown family transfer source trial")
    candidate = record.get("candidate")
    if (not isinstance(candidate, dict)
            or candidate.get("family") not in ENSEMBLE_BASE_FAMILIES
            or record.get("status") != "ok"
            or record.get("purpose") != "primary_search"
            or record.get("worker_started") is not True
            or record.get("training_started") is not True
            or record.get("training_completed") is not True):
        raise ValueError("Transfer source must be a successful ordinary primary supervised model")
    execution = record.get("execution")
    if (not isinstance(execution, dict) or execution.get("status") != "ok"
            or type(execution.get("returncode")) is not int or execution["returncode"] != 0
            or execution_validity_issues(record)):
        raise ValueError("Transfer source execution is unverified or invalid")
    score = record.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
        raise ValueError("Transfer source requires a finite measured outcome")
    if task_type == "regression" and candidate["family"] == "gaussian_nb":
        raise ValueError("GaussianNB source is classification only")
    code = candidate.get("feature_code")
    if code:
        if not isinstance(code, str):
            raise ValueError("Generated source feature code must be text")
        digest = hashlib.sha256(code.encode()).hexdigest()
        if (record.get("feature_applied") is not True
                or record.get("feature_code_sha256") != digest
                or candidate.get("feature_code_sha256", digest) != digest):
            raise ValueError("Generated source code has no verified application/hash")
        isolation = record.get("feature_isolation")
        if (not isinstance(isolation, dict)
                or isolation.get("filesystem_denied") is not True
                or isolation.get("network_denied") is not True
                or isolation.get("input_contains_labels") is not False):
            raise ValueError("Generated source code has no verified X-only isolation")
    elif candidate.get("feature_code_sha256"):
        raise ValueError("Source feature code digest has no executable source")
    elif candidate.get("feature_request"):
        raise ValueError("A pending feature request is not an applied representation")
    _json(candidate)
    return record


def _destination_params(family, params, candidate, task_type):
    from frankenml_models import _clean_parameters
    from frankenml_search import PARAMS, sanitize
    if not isinstance(params, dict) or any(not isinstance(k, str) for k in params):
        raise ValueError("Transfer params must be an object with string keys")
    if set(params) - PARAMS[family] or "best_iteration" in params:
        raise ValueError("Unknown destination parameter or forbidden measured best_iteration")
    # Accept one explicitly requested destination cap, never aliases that the
    # executor may ignore in favour of another cap or the source's fitted count.
    count_key = "iterations" if family == "catboost" else "n_estimators"
    if (set(params) & {"iterations", "n_estimators"}) - {count_key}:
        raise ValueError("Use the destination family's canonical training count")
    boolean_keys = {"extra_trees", "linear_tree"}
    string_keys = {"bootstrap_type", "grow_policy", "residual_loss"}
    for key, value in params.items():
        if key in boolean_keys:
            valid = type(value) is bool
        elif key in string_keys:
            valid = isinstance(value, str)
        else:
            valid = type(value) in {int, float} and math.isfinite(value)
            valid = valid or (key == "max_depth" and value is None and family == "lightgbm")
        if not valid:
            raise ValueError("Malformed destination parameter: " + key)
    proposed = {**candidate, "family": family, "params": copy.deepcopy(params)}
    clean = sanitize(proposed)
    normalized, ignored = _clean_parameters(family, params, task_type)
    if ignored or clean["params"] != params or normalized != params:
        raise ValueError("Destination parameters would be ignored, coerced or clipped")
    effective = effective_config(clean, task_type=task_type)["params"]
    for key, value in params.items():
        if key not in effective or effective[key] != value:
            raise ValueError("Inactive destination parameter: " + key)
    if params.get("residual_loss", "squared") != "squared":
        raise ValueError("Transfer cannot introduce a different residual objective")
    # These library-specific controls are in the executor allowlist, but only
    # active for the stated policies. Reject a silent no-op before any fit.
    if family == "catboost":
        grow = params.get("grow_policy", "SymmetricTree")
        if "min_data_in_leaf" in params and grow == "SymmetricTree":
            raise ValueError("min_data_in_leaf is inactive for SymmetricTree")
        if "subsample" in params and params.get("bootstrap_type", "Bayesian") == "No":
            raise ValueError("subsample is inactive with bootstrap_type No")
    return copy.deepcopy(params)


def _preserved_representation(source, family, task_type):
    from frankenml_search import sanitize
    if source["family"] == "text_linear":
        raise ValueError("A text-vector representation cannot transfer to these tree families")
    if source.get("params", {}).get("residual_loss", "squared") != "squared":
        raise ValueError("Source residual objective cannot be preserved across families")
    representation = {k: copy.deepcopy(v) for k, v in source.items() if k in _REPRESENTATION_KEYS}
    source_effective = effective_config(source, task_type=task_type)
    target = {"family": family, "params": {}, **representation}
    clean = sanitize(target)
    for key, value in representation.items():
        if key not in clean or clean[key] != value:
            raise ValueError("Source representation would be silently changed: " + key)
    target_effective = effective_config(clean, task_type=task_type)
    # Model-native encoding may differ, but explicitly requested feature
    # controls must not disappear or change their meaning in the new family.
    for key in representation.get("features", {}):
        before = source_effective.get("features", {}).get(key)
        after = target_effective.get("features", {}).get(key)
        if before != after:
            raise ValueError("Source feature representation is incompatible: " + key)
    return representation


def validate_family_transfer_action(raw, history, task_type=None):
    """Resolve a typed source reference; never accept a replacement representation."""
    if os.environ.get("FRANKEN_LLM_TOOLKIT", "1") == "0":
        raise ValueError("The research toolkit is disabled in this comparison arm")
    if task_type not in {None, "classification", "regression"}:
        raise ValueError("Family transfer supports classification/regression only")
    if not isinstance(raw, dict) or raw.get("tool") != "propose_family_transfer":
        raise ValueError("Unsupported family transfer tool")
    if set(raw) - _ACTION_KEYS:
        raise ValueError("Unknown transfer fields; representation must come from history")
    identifier = raw.get("source_trial_id")
    if not isinstance(identifier, str) or not identifier or len(identifier) > 200:
        raise ValueError("source_trial_id must name one observed trial")
    family = raw.get("family")
    if not isinstance(family, str) or family not in TRANSFER_FAMILIES:
        raise ValueError("Unsupported destination family")
    record = _source(history, identifier, task_type)
    if family == record["candidate"]["family"]:
        raise ValueError("Family transfer requires a different model family")
    representation = _preserved_representation(record["candidate"], family, task_type)
    params = _destination_params(family, raw.get("params", {}), representation, task_type)
    reason, claims = raw.get("reason", ""), raw.get("evidence_claims", [])
    if not isinstance(reason, str) or len(reason) > 2500:
        raise ValueError("Transfer reason must be text of at most 2500 characters")
    if not isinstance(claims, list):
        raise ValueError("evidence_claims must be a list")
    _json(claims)
    # A caller may attach a verified audit after validation. Never trust an
    # audit arriving through the untrusted action or copied from its source.
    return {"tool": "propose_family_transfer", "source_trial_id": identifier,
        "family": family, "params": params, "reason": reason,
        "evidence_claims": copy.deepcopy(claims)}


def resolve_family_transfer_candidate(action, history, task_type, evidence_audit=None):
    """Build a fresh LLM candidate with exact representation and measured ancestry."""
    action = validate_family_transfer_action(action, history, task_type)
    record = _source(history, action["source_trial_id"], task_type)
    source = record["candidate"]
    representation = _preserved_representation(source, action["family"], task_type)
    source_recipe = {"family": source["family"], "params": source.get("params", {}),
        **{k: source[k] for k in _REPRESENTATION_KEYS if k in source}}
    candidate = {"family": action["family"], "params": copy.deepcopy(action["params"]),
        **representation, "parent_id": action["source_trial_id"], "reference_ids": [],
        "origin": "llm", "changed_component": "model_family",
        "hypothesis": action["reason"] or "Test the measured representation in a different model family",
        "evidence_claims": copy.deepcopy(action["evidence_claims"]),
        "family_transfer": {"schema_version": 1, "tool": "propose_family_transfer",
            "source_trial_id": action["source_trial_id"], "source_family": source["family"],
            "destination_family": action["family"],
            "source_recipe_sha256": hashlib.sha256(_json(source_recipe).encode()).hexdigest(),
            "source_semantic_fingerprint": semantic_fingerprint(source, task_type=task_type),
            "representation_sha256": hashlib.sha256(_json(representation).encode()).hexdigest(),
            "source_split_hash": record.get("split_hash"),
            "training_counts_inherited": False, "new_training_required": True,
            "quality_promotion": False, "publication_authorized": False}}
    if evidence_audit is not None:
        if not isinstance(evidence_audit, dict):
            raise ValueError("Owner evidence audit must be an object")
        _json(evidence_audit)
        candidate["evidence_audit"] = copy.deepcopy(evidence_audit)
    return candidate
