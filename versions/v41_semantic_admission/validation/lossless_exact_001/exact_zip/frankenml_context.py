"""Bounded planner context without silently changing measured recipes."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re


RECIPE_KEYS = {"family", "params", "features", "target_transform", "class_weight_power",
               "max_class_weight", "feature_code", "feature_code_sha256", "feature_request", "cleaning"}


def size(value):
    return len(json.dumps(value, ensure_ascii=False, default=str))


def omit_context_field(container, key):
    """Omit one whole optional semantic block, retaining its source identity.

    No executable leaf is shortened or replaced. The marker is a sibling of
    the missing block, so it cannot be mistaken for a runnable recipe. A
    second packing pass leaves this original binding intact.
    """
    if key not in container:
        return
    original = container.pop(key)
    serialized = json.dumps(original, sort_keys=True, ensure_ascii=False,
                            separators=(",", ":"), allow_nan=False)
    marker = {"reason": "whole_item_exceeds_context_budget", "source_sha256":
              hashlib.sha256(serialized.encode()).hexdigest(),
              "source_characters": len(serialized), "executable": False}
    if isinstance(original, list):
        marker["item_count"] = len(original)
    elif isinstance(original, dict):
        # These are navigation identities only, never a partial recipe.
        marker["identity"] = {k: original[k] for k in (
            "trial_id", "parent_id", "family", "tool", "fingerprint", "semantic_fingerprint")
            if isinstance(original.get(k), str) and len(original[k]) <= 128}
    container.setdefault("context_omissions", {})[key] = marker


def _profile_schema_only(profile, schema):
    optional = copy.deepcopy(profile)
    omit_context_field(optional, "temporal_history_hypothesis")
    result = {"schema": schema}
    if optional.get("context_omissions"):
        result["context_omissions"] = optional["context_omissions"]
    return result


def assert_semantic_context_identity(source, packed):
    """Fail before transport if an executable context view lost its identity.

    This validates delivered recipes, optional recipe collections and tool
    blocks against the pre-pack source. Omitted measured evidence may still
    be retrieved by trial ID; a visible partial recipe is never acceptable.
    """
    def prior_omissions(before, after, path):
        for key, marker in before.get("context_omissions", {}).items():
            if after.get("context_omissions", {}).get(key) != marker:
                raise ValueError("Changed semantic omission binding: " + path)

    def exact_or_omitted(before, after, key, path):
        if key not in before:
            return
        if key in after:
            if before[key] != after[key]:
                raise ValueError("Semantic context identity mismatch: " + path)
            return
        expected = {key: before[key]}
        omit_context_field(expected, key)
        marker = after.get("context_omissions", {}).get(key, {})
        if marker != expected["context_omissions"][key]:
            raise ValueError("Missing semantic context omission binding: " + path)

    def recipes(before, after, path):
        original = {r.get("trial_id"): r for r in before if isinstance(r, dict)}
        for row in after:
            if not isinstance(row, dict):
                continue
            old = original.get(row.get("trial_id"))
            if old is None:
                raise ValueError("Unknown semantic context record: " + path)
            prior_omissions(old, row, path)
            diff = old.get("effective_parent_diff")
            if isinstance(diff, dict):
                delivered = row.get("effective_parent_diff")
                if delivered is None:
                    exact_or_omitted(old, row, "effective_parent_diff", path + ".effective_parent_diff")
                elif delivered != diff:
                    raise ValueError("Parent diff identity mismatch: " + path)
            candidate = old.get("candidate")
            if not isinstance(candidate, dict) or not candidate:
                continue
            if row.get("candidate") == candidate:
                continue
            marker = row.get("recipe_missing", {})
            expected = hashlib.sha256(json.dumps(candidate, sort_keys=True,
                ensure_ascii=False, default=str).encode()).hexdigest()
            if (row.get("candidate") is not None or row.get("recipe_complete") is not False
                    or marker.get("sha256") != expected):
                raise ValueError("Measured recipe identity mismatch: " + path)

    before, after = source.get("budget", {}), packed.get("budget", {})
    prior_omissions(source, packed, "payload")
    prior_omissions(before, after, "budget")
    prior_omissions(source.get("profile", {}), packed.get("profile", {}), "profile")
    for key, value in before.items():
        if key != "context_omissions" and isinstance(value, (dict, list)):
            exact_or_omitted(before, after, key, "budget." + key)
    exact_or_omitted(source.get("profile", {}), packed.get("profile", {}),
                     "temporal_history_hypothesis", "profile.temporal_history_hypothesis")
    for key in ("parents", "recent_experiments"):
        exact_or_omitted(source, packed, key, key)
    recipes(source.get("evidence", []), packed.get("evidence", []), "evidence")
    results = {r.get("trial_id"): r for r in source.get("research_results", []) if isinstance(r, dict)}
    for result in packed.get("research_results", []):
        old = results.get(result.get("trial_id"))
        if old is None:
            raise ValueError("Unknown semantic tool record")
        prior_omissions(old, result, "research_results")
        for key in ("action", "ensemble_inspection", "ensemble_proposal", "transfer_proposal"):
            exact_or_omitted(old, result, key, "research_results." + key)
        for key in ("experiment", "parent"):
            if isinstance(old.get(key), dict) and isinstance(result.get(key), dict):
                recipes([old[key]], [result[key]], "research_results." + key)


def compact_search_state(state, maximum=4500):
    """Keep scheduler decisions actionable and distinct from observed quality.

    This is owner-provided scheduling metadata. It never enters observed_facts
    and never supplies metric/label evidence. Large projections retain explicit
    omissions instead of partial recipes or unmarked loss of queue state.
    """
    if not isinstance(state, dict):
        return {}
    result = copy.deepcopy(state)
    if size(result) <= maximum:
        return result
    digest = hashlib.sha256(json.dumps(state, ensure_ascii=False, sort_keys=True,
                                      default=str).encode()).hexdigest()
    result = {key: copy.deepcopy(value) for key, value in state.items()
              if isinstance(value, (int, float, bool, type(None)))
              or (isinstance(value, str) and len(value) <= 200)}
    result.update(details_omitted=True, full_state_sha256=digest)
    for key, value in state.items():
        if isinstance(value, list):
            selected = []
            for row in value[:6]:
                if not isinstance(row, dict):
                    continue
                item = {k: copy.deepcopy(v) for k, v in row.items()
                        if isinstance(v, (int, float, bool, type(None)))
                        or (isinstance(v, str) and len(v) <= 160)}
                if size({**result, key: selected + [item]}) > maximum - 200:
                    break
                selected.append(item)
            result[key] = selected
            result[key + "_omitted_count"] = len(value) - len(selected)
        elif isinstance(value, dict):
            item = {k: copy.deepcopy(v) for k, v in value.items()
                    if isinstance(v, (int, float, bool, type(None)))
                    or (isinstance(v, str) and len(v) <= 160)}
            if size({**result, key: item}) <= maximum - 200:
                result[key] = item
    return result


def rejection_intent(proposal=None, effective_changes=None):
    """Describe the rejected action, never transport executable code here."""
    def safe(value, path="", depth=0):
        if path.rsplit(".", 1)[-1] == "feature_code" and isinstance(value, str):
            return {"code_sha256": hashlib.sha256(value.encode()).hexdigest()}
        if depth > 12:
            return {"truncated": True, "reason": "nesting_limit"}
        if isinstance(value, float) and not math.isfinite(value):
            return {"invalid_number": str(value)}
        if isinstance(value, dict):
            return {str(k): safe(v, path + "." + str(k), depth + 1) for k, v in value.items()}
        if isinstance(value, list):
            return [safe(v, path, depth + 1) for v in value]
        return value

    proposal = proposal if isinstance(proposal, dict) else {}
    changes = []
    if isinstance(effective_changes, list):
        source = "effective_parent_changes"
        changes = [{k: safe(v, row.get("path", "") if k in {"before", "after"} else k)
                    for k, v in row.items()} for row in effective_changes if isinstance(row, dict)]
        # Effective diffs contain only a source hash, never generated source.
    else:
        source = ("requested_tool_action" if isinstance(proposal.get("tool"), str) else
                  "requested_overrides" if isinstance(proposal.get("overrides"), dict) else "requested_recipe")
        raw = proposal.get("overrides") if source == "requested_overrides" else {
            k: v for k, v in proposal.items() if k in (RECIPE_KEYS if source != "requested_tool_action" else
                {"tool", "trial_id", "baseline_trial_id", "source_trial_id", "columns", "folds"})}
        def flatten(value, path="", depth=0):
            if isinstance(value, dict) and depth < 4 and "$delete" not in value:
                for key, item in value.items():
                    flatten(item, path + "." + str(key) if path else str(key), depth + 1)
            else:
                changes.append({"path": path, "requested": safe(value, path)})
        flatten(raw)
    encoded = json.dumps(changes, ensure_ascii=False, sort_keys=True, default=str)
    visible = []
    for row in changes[:3]:
        compact = {}
        for key, value in row.items():
            text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
            compact[key] = value if len(text) <= 240 else {
                "truncated": True, "json_prefix": text[:60],
                "sha256": hashlib.sha256(text.encode()).hexdigest()}
        visible.append(compact)
    result = {"source": source, "changes": visible, "omitted_changes": max(0, len(changes) - len(visible)),
              "identity_sha256": hashlib.sha256(encoded.encode()).hexdigest()}
    if isinstance(proposal.get("feature_code"), str):
        result["code_sha256"] = hashlib.sha256(proposal["feature_code"].encode()).hexdigest()
    elif isinstance(proposal.get("feature_code_sha256"), str):
        result["code_sha256"] = proposal["feature_code_sha256"][:64]
    return result


def bound_rejection_feedback(payload, maximum):
    """Keep the latest actionable rejection; label omitted tail/history rows."""
    rows = payload.get("recent_proposal_rejections", [])
    if not rows:
        return
    # The producer already bounds each record. Pressure may discard older
    # records, but never turns a nonempty feedback history into an empty list.
    retain = 1 if size(payload) > maximum - 1200 else 3
    payload["recent_proposal_rejections"] = rows[-retain:]
    if retain == 1:
        latest = payload["recent_proposal_rejections"][-1]
        intent = latest.get("intent") or {}
        changes = intent.get("changes", [])
        if len(changes) > 1:
            intent["changes"] = changes[:1]
            intent["omitted_changes"] = intent.get("omitted_changes", 0) + len(changes) - 1
        # record_id binds the full journal record, including omitted text/hash.
        for field in ("proposal_sha256", "error_sha256"):
            if field in latest:
                latest.pop(field)
                latest["details_omitted_for_budget"] = True
        # A reason category alone cannot explain a wrong column, field or
        # citation. Keep its bounded actionable detail when dropping history.
        feedback = latest.get("citation_feedback")
        if isinstance(feedback, dict):
            issues = feedback.get("issues", [])
            feedback["issues"] = issues[:1]
            feedback["omitted_issues"] = feedback.get("omitted_issues", 0) + max(0, len(issues) - 1)
        if size(latest) > 900:
            intent.pop("identity_sha256", None)
            for row in intent.get("changes", []):
                for key, value in list(row.items()):
                    encoded = json.dumps(value, ensure_ascii=False, default=str)
                    if len(encoded) > 120:
                        row[key] = {"truncated": True, "json_prefix": encoded[:40]}
            latest["details_omitted_for_budget"] = True
    summary = payload.setdefault("proposal_rejection_feedback", {})
    total = summary.get("observed_count", len(rows))
    summary.update(visible_count=len(payload["recent_proposal_rejections"]),
                   omitted_count=max(0, total - len(payload["recent_proposal_rejections"])))


def _validate_recipe_patch(patch, family, *, allow_deletions=False):
    """Reject wrong types/unknown controls before the executor can default them."""
    from frankenml_search import PARAMS
    from frankenml_llm_vocabulary import experiment_vocabulary
    if not isinstance(family, str) or family not in PARAMS:
        raise ValueError("Unsupported model family")
    vocabulary = experiment_vocabulary()
    for key in ("params", "features"):
        if key not in patch:
            continue
        values = patch[key]
        if not isinstance(values, dict):
            raise ValueError(key + " must be an object, never null or a scalar")
        allowed = (set(PARAMS[family]) if key == "params" else
                   set(vocabulary["features"]) | set(vocabulary["feature_aliases"]) | {"feature_request"})
        if set(values) - allowed:
            raise ValueError("Unsupported " + key + " controls: " + ", ".join(sorted(set(values) - allowed)))
        if key == "params":
            booleans = {"bootstrap", "extra_trees", "linear_tree", "include_lof", "lambdarank_norm"}
            strings = {"criterion", "bootstrap_type", "grow_policy", "solver", "penalty", "residual_loss",
                       "objective", "loss", "weights", "multiclass_strategy", "covariance_type", "numeric_transform"}
            nullable = {"max_depth", "max_features", "max_samples", "penalty"}
            mixed = {"max_features": {"sqrt", "log2"}, "max_samples": {"auto"}}
            for name, value in values.items():
                if allow_deletions and isinstance(value, dict) and value == {"$delete": True} and value["$delete"] is True:
                    continue
                if value is None and name in nullable:
                    continue
                if name in booleans:
                    valid = isinstance(value, bool)
                elif name in strings:
                    valid = isinstance(value, str)
                else:
                    valid = (not isinstance(value, bool) and isinstance(value, (int, float))) or (
                        isinstance(value, str) and value in mixed.get(name, set()))
                if not valid:
                    raise ValueError("Invalid parameter type for " + name)
                if name == "numeric_transform" and value not in {"quantile", "standard"}:
                    raise ValueError("numeric_transform must be quantile or standard")
        else:
            boolean_features = {"frequency_encoding", "missing_count", "missing_indicators", "row_aggregates",
                "drop_constant", "numeric_coercion", "parse_datetimes", "text_char_ngrams", "log1p"}
            numeric_features = {"numeric_coercion_threshold", "log_skew_threshold", "max_log_features",
                "max_categories", "min_category_count", "max_category_interactions", "interaction_max_cardinality",
                "max_pairwise_features", "onehot_min_frequency", "onehot_max_categories", "text_max_features",
                "text_char_max_features", "text_min_df", "text_max_chars"}
            for raw_name, value in values.items():
                if allow_deletions and isinstance(value, dict) and set(value) == {"$delete"} and value["$delete"] is True:
                    continue
                name = vocabulary["feature_aliases"].get(raw_name, raw_name)
                valid = True
                if name in boolean_features:
                    valid = isinstance(value, bool)
                elif name in numeric_features:
                    valid = not isinstance(value, bool) and isinstance(value, (int, float))
                elif name in {"selected_columns", "drop_columns", "text_columns"}:
                    valid = (name == "selected_columns" and value is None) or (
                        isinstance(value, list) and all(isinstance(item, str) for item in value))
                elif name in {"log_skew", "category_interactions"}:
                    valid = isinstance(value, (bool, list))
                elif name == "pairwise":
                    valid = isinstance(value, (bool, list, dict))
                elif name == "temporal_history":
                    valid = value is None or value is False or isinstance(value, dict)
                elif name == "fitted_transforms":
                    valid = value is None or isinstance(value, dict)
                elif name in {"scaling", "domain_weighting"}:
                    valid = isinstance(value, str)
                if not valid:
                    raise ValueError("Invalid feature type for " + name)
    if "target_transform" in patch:
        transform = patch["target_transform"]
        deletion = allow_deletions and isinstance(transform, dict) and set(transform) == {"$delete"} and transform["$delete"] is True
        if not deletion and (not isinstance(transform, str) or transform not in {"none", "log1p", "signed_log1p"}):
            raise ValueError("target_transform must be an explicit supported string")
    for key in ("class_weight_power", "max_class_weight"):
        if key in patch:
            value = patch[key]
            if allow_deletions and isinstance(value, dict) and set(value) == {"$delete"} and value["$delete"] is True:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(key + " must be a finite number")
    try:
        json.dumps(patch, allow_nan=False)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ValueError("Recipe must be finite JSON") from exc


def resolve_recipe_override(proposal: dict, records: list[dict]) -> dict:
    """Copy a successful recipe; code/reference deletion removes its whole unit.

    Null remains a literal value. An explicit code deletion cannot also request
    replacement code: the caller must choose removal or the normal coder path.
    """
    if not isinstance(proposal, dict):
        raise ValueError("Candidate must be a JSON object")
    allowed = RECIPE_KEYS | {"parent_id", "overrides", "reference_ids", "hypothesis", "evidence_claims", "changed_component"}
    if set(proposal) - allowed:
        raise ValueError("Unknown candidate fields: " + ", ".join(sorted(set(proposal) - allowed)))
    if "overrides" not in proposal:
        if proposal.get("parent_id") is not None:
            raise ValueError("A parent_id requires overrides; complete/partial child recipes are ambiguous. "
                             "Move only intended changes into overrides. For a new family use a complete "
                             "standalone recipe with parent_id=null and reference_ids.")
        required = {"family", "params", "features", "target_transform", "class_weight_power"}
        if required - set(proposal):
            raise ValueError("Standalone recipes require family, params, features, target_transform and class_weight_power")
        _validate_recipe_patch(proposal, proposal.get("family"))
        return copy.deepcopy(proposal)
    parent_id = proposal.get("parent_id")
    parent = next((r for r in reversed(records) if r.get("trial_id") == parent_id), None)
    if not isinstance(parent_id, str) or parent is None or parent.get("status") != "ok":
        raise ValueError("Recipe overrides require a successful observed parent_id")
    recipe = parent.get("candidate")
    if not isinstance(recipe, dict) or not recipe.get("family"):
        raise ValueError("Observed parent has no executable recipe")
    overrides = proposal["overrides"]
    if not isinstance(overrides, dict) or set(overrides) - (RECIPE_KEYS - {"family"}):
        raise ValueError("Overrides contain unsupported keys; family cannot change")
    _validate_recipe_patch(overrides, recipe["family"], allow_deletions=True)
    if proposal.get("family", recipe["family"]) != recipe["family"]:
        raise ValueError("Recipe overrides cannot change family")
    def is_delete(value):
        return isinstance(value, dict) and set(value) == {"$delete"} and value["$delete"] is True

    if "feature_code" in overrides and not is_delete(overrides["feature_code"]):
        raise ValueError("Override feature_code only with $delete; use the feature coder for new code")
    mixed = (RECIPE_KEYS - {"family"}) & set(proposal)
    if mixed:
        raise ValueError("Put recipe changes inside overrides, not beside it")

    code_fields = ("feature_code", "feature_code_sha256")
    remove_code = any(is_delete(overrides.get(key)) for key in code_fields)
    if remove_code:
        if not any(isinstance(recipe.get(key), str) and recipe[key] for key in code_fields):
            raise ValueError("Generated-code removal is a no-op: observed parent has no executable code or code reference")
        if any(key in overrides and not is_delete(overrides[key]) for key in code_fields):
            raise ValueError("Ambiguous generated-code removal and replacement/reference; use only $delete for code fields")
        request_patches = [overrides["feature_request"]] if "feature_request" in overrides else []
        feature_patch = overrides.get("features")
        if isinstance(feature_patch, dict) and "feature_request" in feature_patch:
            request_patches.append(feature_patch["feature_request"])
        if any(value is not None and not is_delete(value) for value in request_patches):
            raise ValueError("Ambiguous generated-code removal and feature_request; request replacement code separately without $delete")

    def merge(base, patch, depth=0):
        if depth > 12:
            raise ValueError("Recipe override nesting exceeds the supported depth")
        result = copy.deepcopy(base) if isinstance(base, dict) else {}
        for key, value in patch.items():
            if is_delete(value):
                result.pop(key, None)
            elif isinstance(value, dict):
                if "$delete" in value:
                    raise ValueError("Deletion must be exactly {\"$delete\": true}")
                result[key] = merge(result.get(key), value, depth + 1)
            else:
                result[key] = copy.deepcopy(value)
        return result

    result = merge({k: v for k, v in recipe.items() if k in RECIPE_KEYS}, overrides)
    if remove_code:
        # A visible recipe may expose only the hash while its raw successful
        # parent stores executable source. Never leave either form active, or
        # let an inherited request silently regenerate the just-removed code.
        for key in (*code_fields, "feature_request"):
            result.pop(key, None)
        if isinstance(result.get("features"), dict):
            result["features"].pop("feature_request", None)
    for key in ("hypothesis", "reference_ids", "evidence_claims", "changed_component"):
        if key in proposal:
            result[key] = copy.deepcopy(proposal[key])
    result["parent_id"] = parent_id
    return result


def measured_recipe(record):
    """Prefer the worker-normalized configuration, retaining code by exact hash."""
    candidate = record.get("candidate") or {}
    if candidate.get("family") == "llm_ensemble":
        # Execution fingerprints deliberately omit trial IDs, while the planner
        # needs those observed references to propose a revised composition.
        recipe = {"family": "llm_ensemble", "ensemble": copy.deepcopy(candidate["ensemble"])}
        for member in recipe["ensemble"].get("members", []):
            base = member.get("recipe", {})
            code = base.pop("feature_code", None)
            if isinstance(code, str) and code:
                base["feature_code_sha256"] = hashlib.sha256(code.encode()).hexdigest()
        return recipe
    effective = record.get("effective_config")
    source = effective if isinstance(effective, dict) and effective.get("family") else candidate
    recipe = {k: copy.deepcopy(v) for k, v in source.items() if k in RECIPE_KEYS and k != "feature_code"}
    code = candidate.get("feature_code")
    if isinstance(code, str) and code:
        recipe["feature_code_sha256"] = hashlib.sha256(code.encode()).hexdigest()
        recipe.pop("feature_request", None)
    elif candidate.get("feature_code_sha256"):
        recipe["feature_code_sha256"] = candidate["feature_code_sha256"]
    elif candidate.get("feature_request"):
        recipe["feature_request"] = copy.deepcopy(candidate["feature_request"])
    if candidate.get("parent_id"):
        recipe["parent_id"] = candidate["parent_id"]
    return recipe


def _recipe_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    default=str).encode()).hexdigest()


def _normalization_changes(requested, effective):
    """Bounded, type-aware differences on paths present in both recipes."""
    changes, visited, truncated = [], 0, False

    def visit(left, right, path, depth=0):
        nonlocal visited, truncated
        visited += 1
        if visited > 2048 or depth > 12:
            truncated = True
            return
        if isinstance(left, dict) and isinstance(right, dict):
            # Inspect executable scalar settings before large feature lists.
            keys = sorted(left.keys() & right.keys(), key=lambda key: (key != "params", str(key)))
            for key in keys:
                visit(left[key], right[key], f"{path}.{key}" if path else str(key), depth + 1)
                if visited > 2048:
                    break
        elif isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
            for index, (a, b) in enumerate(zip(left, right)):
                visit(a, b, f"{path}[{index}]", depth + 1)
                if visited > 2048:
                    break
        elif type(left) is not type(right) or left != right:
            def scalar(value):
                if value is None or isinstance(value, (bool, int, float)):
                    return value if not isinstance(value, float) or math.isfinite(value) else str(value)
                return value[:120] if isinstance(value, str) else {"sha256": _recipe_digest(value)}
            changes.append({"path": path[:180], "requested": scalar(left), "effective": scalar(right),
                            "requested_type": type(left).__name__, "effective_type": type(right).__name__})

    visit(requested, effective, "")
    changes.sort(key=lambda row: (row["requested_type"] == row["effective_type"], row["path"]))
    return {"scope": "common_requested_effective_paths; added defaults excluded",
            "changes": changes[:4], "changes_found": len(changes),
            "scan_truncated": truncated, "changes_omitted": max(0, len(changes) - 4)}


def _bound_execution_failure(value, maximum=2600):
    """Keep an actionable error even when its exact recipe cannot fit."""
    result = copy.deepcopy(value)
    if size(result) > maximum:
        omit_recipe(result, "failed_requested_recipe_exceeds_context_budget")
    if size(result) > maximum:
        result["error"] = result.get("error", "")[-240:]
        diff = result.get("requested_effective_diff", {})
        changes = diff.get("changes", [])
        diff["changes"] = changes[:1]
        diff["changes_omitted"] = diff.get("changes_omitted", 0) + max(0, len(changes) - 1)
    if size(result) > maximum:
        # The error and type difference have priority over a redundant recovery
        # instruction. A failed trial is never an eligible override parent.
        result.pop("parent_recovery", None)
        if "recipe_missing" in result:
            result["recipe_missing"].pop("instruction", None)
        result["error"] = result.get("error", "")[-160:]
    return result


def latest_execution_failure(history):
    """Return the last actionable failed trial, using raw requested/effective recipes.

    No data rows are inspected. The result is independent of parent ranking and
    remains useful when there is no budget for inspect_trial or feature coding.
    ``parent_recovery`` restores only a verified successful parent, never the
    failed experiment itself. A missing recipe is explicitly marked as such.
    """
    failed = next((row for row in reversed(history) if isinstance(row, dict)
                   and row.get("status") not in (None, "ok", "pending", "running")
                   and (row.get("error") or row.get("failure"))), None)
    if failed is None:
        return None
    candidate = failed.get("candidate") or {}
    requested = measured_recipe({"candidate": candidate})
    effective = measured_recipe(failed)
    failure = failed.get("failure") or {}
    failure = failure if isinstance(failure, dict) else {"category": str(failure)}
    error = str(failed.get("error") or failure.get("message") or failure.get("category", ""))
    # Prefer the final inner exception over a generic worker RuntimeError.
    errors = re.findall(r"(?:^|\n)([\w.]+(?:Error|Exception)):\s*([^\n]*)", error[-4096:])
    exception = errors[-1][0] if errors else str(failure.get("exception_type", "unknown"))
    parent_id = candidate.get("parent_id")
    parent = next((row for row in reversed(history) if isinstance(row, dict)
                   and isinstance(parent_id, str) and bool(parent_id)
                   and row.get("trial_id") == parent_id and row.get("status") == "ok"), None)
    result = {"trial_id": str(failed.get("trial_id", ""))[:160],
              "status": str(failed.get("status", "failed"))[:40],
              "family": str(candidate.get("family", "unknown"))[:80],
              "origin": str(failed.get("origin", candidate.get("origin", "unknown")))[:40],
              "quality_measured": False,
              "failure": {"category": str(failure.get("category", "execution"))[:80],
                          "quality_measured": False},
              "exception_type": exception[-160:], "error": error[-480:],
              "error_sha256": hashlib.sha256(error.encode()).hexdigest(),
              "requested_recipe_sha256": _recipe_digest(requested),
              "effective_recipe_sha256": _recipe_digest(effective),
              "requested_effective_diff": _normalization_changes(requested, effective),
              "candidate": requested, "recipe_complete": bool(requested.get("family")),
              "recipe_basis": "requested_candidate", "parent_id": parent_id,
              "successful_parent_id": parent_id if parent is not None else None,
              "successful_parent_verified": parent is not None}
    if parent is not None:
        result["parent_recipe_sha256"] = _recipe_digest(measured_recipe(parent))
        result["parent_recovery"] = {
            "use_exact_parent_override": {"parent_id": parent_id, "overrides": {}},
            "scope": "Restores successful parent only; does not recreate the failed change."}
    return _bound_execution_failure(result)


def _small(value, depth=0):
    if depth > 6:
        return None
    if isinstance(value, dict):
        return {str(k)[:160]: _small(v, depth + 1) for k, v in list(value.items())[:32]}
    if isinstance(value, (list, tuple)):
        return [_small(v, depth + 1) for v in value[:8]]
    if isinstance(value, str):
        return value[:240]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return copy.deepcopy(value)


def compact_diagnostics(diagnostics, narrow=False):
    """Keep decision-relevant task diagnoses, even under context pressure."""
    if not isinstance(diagnostics, dict):
        return {}
    result = {k: _small(diagnostics[k]) for k in (
        "metric", "direction", "n_rows", "scope", "score", "macro_f1", "accuracy",
        "balanced_accuracy", "weighted_f1", "rmse", "mae", "r2") if k in diagnostics}
    count = 2 if narrow else 4
    classes = diagnostics.get("weakest_classes", diagnostics.get("per_class"))
    if isinstance(classes, list):
        valid = [r for r in classes if isinstance(r, dict)]
        valid.sort(key=lambda r: r.get("f1", 1.) if isinstance(r.get("f1", 1.), (int, float)) else 1.)
        result["weakest_classes"] = [{k: _small(r[k]) for k in (
            "class_index", "class_label", "support", "predicted_count", "precision", "recall", "f1") if k in r}
            for r in valid[:count]]
    for key in ("largest_confusions", "residual_by_target_decile"):
        if isinstance(diagnostics.get(key), list):
            result[key] = _small(diagnostics[key][:count])
    for key in ("feature_error_slices", "query_error_summary", "paired_queries", "anomaly", "validation_audit"):
        detail = diagnostics.get(key)
        if not isinstance(detail, dict):
            continue
        result[key] = _small(detail)
        for field, limit in (("slices", count), ("folds", 2), ("by_query_size", 3),
                             ("top_score_feature_contrasts", 2)):
            if isinstance(detail.get(field), list):
                result[key][field] = _small(detail[field][:limit])
        # Long repeated prose is less useful than the measured direction/support.
        result[key].pop("limitations", None)
        if narrow:
            result[key].pop("interpretation", None)
    return result


def compact_history_diagnostics(value, narrow=False):
    """Keep measured support/errors without copying row data or authorizing selection."""
    if not isinstance(value, dict):
        return None
    result = {k: copy.deepcopy(value[k]) for k in (
        "status", "rows", "invalid_time_rows", "strictly_earlier_periods_only") if k in value}
    support = value.get("training_support")
    if isinstance(support, dict):
        result["training_support"] = {k: copy.deepcopy(support[k]) for k in (
            "policy", "scope", "key_index", "training_rows", "training_periods",
            "warm_training_rows", "cold_training_rows", "warm_training_fraction",
            "nonzero_training_baseline_rows", "requested_baseline", "effective_baseline",
            "fallback_applied", "reason", "validation_labels_used", "query_rows_used",
            "recomputed_for_each_fit", "requested_residual_loss", "effective_loss",
            "training_target_scale", "fair_c_source") if k in support}
    keys = value.get("keys", [])
    result["keys"] = []
    for key in keys[:1 if narrow else 3]:
        row = {k: copy.deepcopy(key[k]) for k in (
            "key_index", "cold_rows", "warm_rows", "history_available_fraction", "period_depth_rows") if k in key}
        row["errors"] = {group: {k: stats.get(k) for k in ("rows", "rmse", "mae", "bias", "squared_error_fraction")}
            for group, stats in key.get("errors", {}).items() if isinstance(stats, dict)}
        result["keys"].append(row)
    result["omitted_keys"] = max(0, len(keys) - len(result["keys"]))
    result["full_diagnostics_sha256"] = hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
    result["scope"] = "aggregate fitted-window diagnostics; not a quality-gate override"
    return result


def decision_record(record, narrow=False):
    result = {k: copy.deepcopy(record[k]) for k in (
        "trial_id", "status", "origin", "score", "utility", "best_iteration") if k in record}
    recipe = measured_recipe(record)
    if recipe:
        result["candidate"] = recipe
        result["recipe_complete"] = True
    elif record.get("recipe_missing"):
        result["candidate"] = None
        result["recipe_missing"] = copy.deepcopy(record["recipe_missing"])
        result["recipe_complete"] = False
    if record.get("failure"):
        result["failure"] = _small(record["failure"])
    if isinstance(record.get("ensemble_training"), dict):
        result["ensemble_training"] = copy.deepcopy(record["ensemble_training"])
    history = record.get("temporal_history_diagnostics")
    if history is None:
        history = (record.get("metadata") or {}).get("temporal_history", {}).get("validation_diagnostics")
    if isinstance(history, dict):
        result["temporal_history_diagnostics"] = compact_history_diagnostics(history, narrow=narrow)
    if record.get("error"):
        result["error"] = str(record["error"])[-240:]
    diagnostics = compact_diagnostics(record.get("diagnostics"), narrow=narrow)
    if diagnostics:
        result["diagnostics"] = diagnostics
    if record.get("effective_parent_diff"):
        result["effective_parent_diff"] = copy.deepcopy(record["effective_parent_diff"])
    if record.get("context_omissions"):
        result["context_omissions"] = copy.deepcopy(record["context_omissions"])
    return result


def omit_recipe(record, reason="recipe_exceeds_context_budget"):
    """Explicit omission with a usable exact-parent override, never a partial recipe."""
    recipe = record.pop("candidate", None)
    if not recipe:
        return
    record["candidate"] = None
    record["recipe_complete"] = False
    record["recipe_missing"] = {"reason": reason, "trial_id": record.get("trial_id"),
        "sha256": hashlib.sha256(json.dumps(recipe, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest(),
        "instruction": "Use parent_id plus overrides; the executor copies the complete observed recipe. Do not reconstruct defaults."}
    if recipe.get("family") == "llm_ensemble":
        spec = recipe.get("ensemble", {})
        record["recipe_missing"]["instruction"] = "Use inspect_trial for the full composition; revise it with propose_blend/propose_stack and observed base member IDs. Direct overrides are unsupported."
        record["recipe_missing"]["method"] = spec.get("method")
        record["recipe_missing"]["member_ids"] = [m["trial_id"] for m in spec.get("members", []) if m.get("trial_id")]
        return
    if record.get("status") == "ok":
        record["recipe_missing"]["use_exact_parent_override"] = {"parent_id": record.get("trial_id"), "overrides": {}}
    else:
        record["recipe_missing"]["instruction"] = "Recipe omitted; this unsuccessful trial cannot be an override parent."


def minimal_diagnostics(diagnostics):
    """Last-resort task evidence; numbers and uncertainty flags stay intact."""
    detail = compact_diagnostics(diagnostics, narrow=True)
    result = {k: v for k, v in detail.items() if isinstance(v, (int, float, bool)) or k in {"metric", "direction", "scope"}}
    row_keys = {
        "weakest_classes": ("class_index", "class_label", "support", "predicted_count", "precision", "recall", "f1"),
        "largest_confusions": ("true_class_index", "predicted_class_index", "count"),
        "residual_by_target_decile": ("decile", "count", "mae", "rmse", "mean_residual"),
        "slices": ("feature", "kind", "slice", "count", "mean_loss", "loss_ratio"),
        "top_score_feature_contrasts": ("feature", "median_shift", "standardized_mean_difference"),
    }
    for key in ("weakest_classes", "largest_confusions", "residual_by_target_decile"):
        if key in detail:
            result[key] = [{k: row[k] for k in row_keys[key] if k in row} for row in detail[key][:1] if isinstance(row, dict)]
    fields = {
        "feature_error_slices": ("available", "scope", "baseline_loss", "metric", "slices"),
        "query_error_summary": ("available", "queries", "mean_ndcg", "zero_relevance_queries", "worst_quartile_ndcg"),
        "paired_queries": ("available", "queries", "mean_delta", "standard_error", "descriptive_interval", "informative_queries"),
        "anomaly": ("labels_used", "external_quality_observable", "nondegenerate", "perturbation_probe", "top_score_feature_contrasts"),
        "validation_audit": ("available", "scope", "paired_folds", "mean_utility_gain", "min_utility_gain", "stability", "statistical_significance_established", "folds"),
    }
    for key, keys in fields.items():
        if key not in detail:
            continue
        result[key] = {k: detail[key][k] for k in keys if k in detail[key]}
        for name in ("slices", "top_score_feature_contrasts"):
            if name in result[key]:
                result[key][name] = [{k: row[k] for k in row_keys[name] if k in row} for row in result[key][name][:1] if isinstance(row, dict)]
        if "perturbation_probe" in result[key]:
            probe = result[key]["perturbation_probe"]
            result[key]["perturbation_probe"] = {k: probe[k] for k in ("available", "finite", "rank_correlation", "rows", "labels_used") if k in probe}
        if "folds" in result[key]:
            result[key]["folds"] = [{k: row[k] for k in ("fold_id", "candidate_status", "parent_status", "candidate_score", "parent_score", "utility_gain") if k in row}
                                      for row in result[key]["folds"][:2]] if isinstance(result[key]["folds"], list) else []
    return result


def project_secondary_history(history):
    """One stable, independently replayable projection for paired diagnostics."""
    projected = compact_history_diagnostics(history, narrow=True)
    projected.pop("scope", None)
    projected.pop("full_diagnostics_sha256", None)
    for key in projected["keys"]:
        key.pop("history_available_fraction", None)
        for errors in key.get("errors", {}).values():
            errors.pop("mae", None)
            errors.pop("bias", None)
    return projected


def compact_tool_result(result, maximum=3200):
    from frankenml_evidence_memory import (compact_code_inspection, secondary_history_binding,
                                          visible_secondary_history_binding, sha256)
    value = {k: _small(result[k]) for k in (
        "trial_id", "tool", "status", "score", "utility", "scope", "error", "reason",
        "cached_from", "new_training_performed", "retrieved_trial_id", "per_fit_time_cap_seconds",
        "acceptance_criterion", "baseline_record_id", "candidate_record_sha256",
        "baseline_record_sha256", "baseline_source_kind", "baseline_trial_id") if k in result}
    if "context_omissions" in result:
        value["context_omissions"] = copy.deepcopy(result["context_omissions"])
    if "action" in result:
        value["action"] = copy.deepcopy(result["action"])
    if isinstance(result.get("screening"), dict):
        # This is deliberately not validation_audit: a reduced-training-data
        # curve cannot become paired secondary confirmation by renaming fields.
        value["screening"] = _small(result["screening"])
    for key in ("ensemble_inspection", "ensemble_proposal", "transfer_proposal"):
        if isinstance(result.get(key), dict):
            value[key] = copy.deepcopy(result[key])
    if isinstance(result.get("generated_code"), dict):
        value["generated_code"] = compact_code_inspection(result["generated_code"], maximum=1500)
    if isinstance(result.get("inspection"), dict):
        from frankenml_exploration import compact_inspection
        value["inspection"] = compact_inspection(result["inspection"], maximum=2400)
    if isinstance(result.get("representation"), dict):
        value["representation"] = {k: _small(result["representation"][k]) for k in (
            "representation", "model_training_performed", "transformer_fitted", "fitted_on")
            if k in result["representation"]}
        if result["representation"].get("fitted_transform_metadata"):
            value["representation"]["fitted_transform_metadata_sha256"] = hashlib.sha256(
                json.dumps(result["representation"]["fitted_transform_metadata"], sort_keys=True,
                           ensure_ascii=False, default=str).encode()).hexdigest()
    for key in ("experiment", "parent"):
        if isinstance(result.get(key), dict):
            value[key] = decision_record(result[key])
    if isinstance(result.get("diagnostics"), dict):
        value["diagnostics"] = compact_diagnostics(result["diagnostics"])
    history_folds = []
    invalid_history = []
    # bound_payload can compact an already delivered tool view a second time.
    # Preserve its original source identity; hashing this lossy projection as a
    # new source would sever provenance and silently erase useful diagnostics.
    already_projected = "evaluations" not in result
    if already_projected:
        for field in ("source_result_sha256", "temporal_history_folds_omitted", "temporal_history_unverified"):
            if field in result:
                value[field] = copy.deepcopy(result[field])
        for fold in result.get("temporal_history_folds", [])[:8]:
            if visible_secondary_history_binding(result, fold):
                history_folds.append(copy.deepcopy(fold))
            elif isinstance(fold, dict):
                invalid_history.append(fold.get("fit_trial_id"))
    for side in ("candidate", "baseline"):
        for fold in result.get("evaluations", {}).get(side, [])[:4]:
            history = fold.get("temporal_history_diagnostics")
            if isinstance(history, dict):
                provenance = secondary_history_binding(result, side, fold)
                if provenance is None:
                    invalid_history.append(fold.get("fit_trial_id"))
                    continue
                projected = project_secondary_history(history)
                provenance["projection_sha256"] = sha256(projected)
                history_folds.append({"side": side, "fold_id": fold.get("fold_id"),
                    "fit_trial_id": fold.get("fit_trial_id"),
                    "provenance": provenance, "history": projected})
    if history_folds:
        if not already_projected:
            value["source_result_sha256"] = sha256(result)
        value["temporal_history_folds"] = history_folds
    if invalid_history:
        value["temporal_history_unverified"] = {"fit_trial_ids": invalid_history,
            "reason": "incomplete_or_missing_source_binding", "citable": False}
    # Action/proposal structures may contain nested executable recipes. Drop
    # optional whole blocks before measured outcomes, never truncate leaves.
    for key in ("action", "ensemble_proposal", "transfer_proposal", "ensemble_inspection"):
        if size(value) > maximum:
            omit_context_field(value, key)
    if size(value) > maximum and history_folds and isinstance(value.get("diagnostics"), dict):
        # Fold outcome detail repeats the same scores in the paired summary.
        # Shorten that existing view before evicting every source-bound slice.
        # mean/min/stability and paired fold outcomes remain exact and visible.
        value["diagnostics"] = minimal_diagnostics(value["diagnostics"])
    if size(value) > maximum:
        # Keep complete bound folds where they fit. Dropping *all* diagnostics
        # whenever four folds are too large made the new evidence unusable.
        # Outcome summaries remain separate and never imply omitted gains.
        omitted = []
        prior_omission = copy.deepcopy(value.get("temporal_history_folds_omitted", {}))
        while size(value) > maximum and value.get("temporal_history_folds"):
            omitted.insert(0, value["temporal_history_folds"].pop())
            value["temporal_history_folds_omitted"] = {
                "count": len(omitted) + prior_omission.get("count", 0), "reason": "context_budget",
                "fit_trial_ids": [row["fit_trial_id"] for row in omitted] + prior_omission.get("fit_trial_ids", []),
                "sha256": sha256({"newly_omitted": omitted, "prior_omission": prior_omission})}
        if not value.get("temporal_history_folds"):
            value.pop("temporal_history_folds", None)
            value.pop("source_result_sha256", None)
    if size(value) > maximum:
        value.pop("parent", None)
    if size(value) > maximum:
        for key in ("experiment",):
            if key in value:
                value[key] = decision_record(value[key], narrow=True)
        if "diagnostics" in value:
            value["diagnostics"] = compact_diagnostics(value["diagnostics"], narrow=True)
        for key in ("reason", "error", "scope"):
            value.pop(key, None)
    if size(value) > maximum and "experiment" in value:
        omit_recipe(value["experiment"])
    if size(value) > maximum:
        # Pathological long labels/prose must not defeat the bound. Preserve
        # scalar fold outcomes or at least one supported class/query diagnosis.
        for target in (value, value.get("experiment", {})):
            d = target.get("diagnostics", {})
            for key in list(d):
                if size(value) <= maximum:
                    break
                if key not in {"weakest_classes", "paired_queries", "validation_audit", "anomaly", "feature_error_slices"}:
                    d.pop(key)
            for key in ("weakest_classes",):
                if size(value) > maximum and isinstance(d.get(key), list):
                    d[key] = d[key][:1]
        value["details_truncated"] = True
    if size(value) > maximum:
        omit_context_field(value, "action")
        for target in (value, value.get("experiment", {})):
            omit_context_field(target, "effective_parent_diff")
            if "diagnostics" in target:
                target["diagnostics"] = minimal_diagnostics(target["diagnostics"])
    if size(value) > maximum:
        # Keep only the requested record, diagnosis and explicit recipe state.
        value = {k: v for k, v in value.items() if k in {
            "trial_id", "tool", "status", "score", "utility", "retrieved_trial_id", "experiment", "diagnostics",
            "generated_code", "inspection", "representation", "baseline_record_id", "baseline_source_kind", "acceptance_criterion", "screening",
            "ensemble_inspection", "ensemble_proposal", "transfer_proposal",
            "source_result_sha256", "temporal_history_folds", "temporal_history_folds_omitted",
            "temporal_history_unverified", "context_omissions"}}
        value["details_truncated"] = True
    if size(value) > maximum and "generated_code" in value:
        value["generated_code"] = compact_code_inspection(value["generated_code"], maximum=900)
    if size(value) > maximum and "inspection" in value:
        value["inspection"] = compact_inspection(value["inspection"], maximum=1000)
    if size(value) > maximum and "ensemble_inspection" in value:
        omit_context_field(value, "ensemble_inspection")
        value["details_truncated"] = True
    return value


def bound_payload(payload, maximum, make_facts, memory_fallback=None):
    """Trim context by usefulness; recipes are exact or explicitly unavailable."""
    # Final review and role-specific callers may supply a smaller evidence
    # envelope. Missing optional containers do not authorize any new facts.
    for key in ("task", "profile", "budget", "experiment_ledger"):
        payload.setdefault(key, {})
    for key in ("research_skills", "evidence", "research_results", "parent_comparisons",
                "recent_proposal_rejections", "parent_ids", "recent_ids"):
        payload.setdefault(key, [])
    cap = maximum - 1200
    over = lambda: size(payload) > cap
    if isinstance(payload.get("latest_execution_failure"), dict):
        payload["latest_execution_failure"] = _bound_execution_failure(payload["latest_execution_failure"])
    if over():
        payload["context_truncated"] = True
        for key in ("dictionary", "feature_sample_records"):
            payload["profile"].pop(key, None)
        for card in payload["research_skills"]:
            card["procedure"] = card.get("procedure", [])[:2]
    # General instructions are reconstructible; fresh admission errors are
    # run-specific evidence. Adding a skill must not erase the parser/queue
    # feedback chain before the ordinary instruction compaction is attempted.
    bound_rejection_feedback(payload, maximum)
    if over():
        payload["evidence"] = [decision_record(r, narrow=True) for r in payload["evidence"]]
        ledger = payload["experiment_ledger"]
        ledger["adverse_parent_comparisons"] = ledger.get("adverse_parent_comparisons", [])[-2:]
        ledger["failed_trials"] = ledger.get("failed_trials", [])[-2:]
        ledger["best_by_family"] = ledger.get("best_by_family", [])[:4]
    if over():
        payload["research_skills"] = [{k: c[k] for k in ("id", "sha256", "tools") if k in c}
                                      for c in payload["research_skills"]]
        payload["profile"] = _profile_schema_only(payload["profile"],
            [{k: row[k] for k in ("name", "dtype", "role", "unit") if k in row}
             for row in payload["profile"].get("schema", [])[:20]])
        payload["task"] = {k: payload["task"][k] for k in ("task_type", "metric", "research_contract") if k in payload["task"]}
        for key, value in list(payload["budget"].items()):
            if key != "context_omissions" and not isinstance(value, (int, float, bool, type(None))):
                omit_context_field(payload["budget"], key)
        # Legacy planning uses these lists instead of the adaptive evidence
        # envelope. They obey the same exact-or-whole-omitted contract.
        for key in ("recent_experiments", "parents"):
            if over():
                omit_context_field(payload, key)
    while over() and len(payload["research_results"]) > 1:
        omitted = payload["research_results"].pop(0)
        payload.setdefault("research_results_omitted", []).append({
            "trial_id": omitted.get("trial_id"), "tool": omitted.get("tool"),
            "retrieved_trial_id": omitted.get("retrieved_trial_id"),
            "reason": "older_result_exceeds_context_budget"})
    # Prefer the latest retrieved recipe and a recent measured parent/child to
    # older queue metadata; retain the first parent's diagnosis for feedback.
    while over() and len(payload["evidence"]) > 2:
        remove = next((i for i, row in enumerate(payload["evidence"])
                       if row.get("trial_id") not in payload["parent_ids"]), 1)
        payload["evidence"].pop(remove)
    if over():
        payload["profile"] = _profile_schema_only(payload["profile"], payload["profile"].get("schema", [])[:5])
        payload["experiment_ledger"] = {k: v for k, v in payload["experiment_ledger"].items()
                                          if isinstance(v, (int, float, bool, type(None)))}
        payload["parent_comparisons"] = payload["parent_comparisons"][-2:]
    if over():
        for r in payload["evidence"]:
            omit_context_field(r, "effective_parent_diff")
        payload["research_skills"] = []
        payload["profile"] = _profile_schema_only(payload["profile"], [])
        payload["parent_comparisons"] = [{k: c[k] for k in ("parent_id", "child_id", "parent_score", "child_score", "utility_delta", "changed_components", "outcome") if k in c}
                                         for c in payload["parent_comparisons"]]
        if isinstance(payload.get("latest_execution_failure"), dict):
            payload["latest_execution_failure"] = _bound_execution_failure(
                payload["latest_execution_failure"], maximum=1700)
    if over():
        for r in payload["evidence"]:
            omit_recipe(r)
            if not over():
                break
    if over():
        payload["request"] = "Choose one affordable experiment or research action. Copy the exact parent through parent_id and overrides if its recipe is omitted. Cite observed facts; respect llm_budget."
        payload["task"] = {k: payload["task"][k] for k in ("task_type", "metric", "research_contract") if k in payload["task"]}
        for r in payload["evidence"]:
            if "diagnostics" in r:
                r["diagnostics"] = minimal_diagnostics(r["diagnostics"])
        for r in payload["research_results"]:
            for target in (r, r.get("experiment", {})):
                if "diagnostics" in target:
                    target["diagnostics"] = minimal_diagnostics(target["diagnostics"])
                omit_context_field(target, "effective_parent_diff")
            omit_context_field(r, "action")
    if over():
        for r in payload["research_results"]:
            if isinstance(r.get("experiment"), dict):
                omit_recipe(r["experiment"])
        payload["research_results"] = [compact_tool_result(r, maximum=2200) for r in payload["research_results"]]
    if over() and callable(memory_fallback):
        # A smaller memory view is optional and may have a higher minimum than
        # a guessed fixed limit. Do not construct it when the payload fits.
        memory_fallback = memory_fallback()
    if over() and isinstance(memory_fallback, dict):
        # This view was rebuilt from all original records, so its omitted-result
        # count and identity hash remain exact after discarding visible rows.
        existing = payload.get("research_memory") or {}
        if size(memory_fallback) < size(existing):
            payload["research_memory"] = {**copy.deepcopy(memory_fallback), **{
                k: existing[k] for k in ("archive_file", "archive_persisted") if k in existing}}
    if over() and payload.get("parent_comparisons") and isinstance(payload.get("research_memory"), dict):
        # Protected latest LLM/parent facts live in research_memory. Old recent
        # comparisons must not crowd out required execution/tool status facts.
        # Without that memory view (toolkit off), these comparisons may be the
        # only delivered numerical evidence for a required reviewed trial.
        payload["parent_comparisons_omitted_for_budget"] = len(payload["parent_comparisons"])
        payload["parent_comparisons"] = []
    if over() and payload.get("recent_proposal_rejections"):
        # Newly protected admission feedback must not exceed the wire cap or
        # evict execution failures, latest LLM deltas, tool results and review
        # requirements. Older parent recipes remain retrievable by their IDs.
        required = payload.get("review_requirements") or {}
        protected_ids = set(required.get("reviewed_trial_ids", []))
        latest = (payload.get("research_memory") or {}).get("latest_llm_parent_comparison") or {}
        protected_ids.update(x for x in (latest.get("trial_id"), latest.get("parent_id")) if x)
        while over():
            index = next((i for i in range(len(payload["evidence"]) - 1, -1, -1)
                          if payload["evidence"][i].get("trial_id") not in protected_ids), None)
            if index is None:
                break
            omitted = payload["evidence"].pop(index)
            payload.setdefault("evidence_omitted_for_rejection_feedback", []).append({
                "trial_id": omitted.get("trial_id"),
                "sha256": hashlib.sha256(json.dumps(omitted, sort_keys=True, default=str).encode()).hexdigest()})
    visible = {r.get("trial_id") for r in payload["evidence"]}
    payload["parent_ids"] = [t for t in payload["parent_ids"] if t in visible]
    payload["recent_ids"] = [t for t in payload["recent_ids"] if t in visible]
    ledger = payload["experiment_ledger"]
    for kind, total, rows in (("adverse_comparisons", "adverse_comparisons_total", "adverse_parent_comparisons"),
                             ("failures", "failures_total", "failed_trials"), ("family_bests", "family_count", "best_by_family")):
        ledger["omitted_" + kind] = ledger.get(total, 0) - len(ledger.get(rows, []))
    payload["observed_facts"] = make_facts(payload)
    required = payload.get("review_requirements") or {}
    protected = set()
    if required:
        required_ids = set(required.get("reviewed_trial_ids", []) + required.get("reviewed_research_ids", []))
        protected = {i + ":" + field for i in required_ids for field in (
            "score", "status", "failure.category", "parent_comparison.parent_id", "parent_comparison.utility_delta")}
    memory = payload.get("research_memory") or {}
    latest = memory.get("latest_llm_parent_comparison") or {}
    if latest.get("comparison_available") and latest.get("trial_id"):
        protected.update(latest["trial_id"] + ":" + name for name in
                         ("score", "parent_comparison.parent_id", "parent_comparison.utility_delta"))
    for row in memory.get("negative_secondary_comparisons", []):
        if row.get("trial_id"):
            protected.update(row["trial_id"] + ":" + name for name in (
                "validation_audit.mean_utility_gain", "validation_audit.min_utility_gain", "acceptance.evaluation"))
    if size(payload) > maximum:
        # Repeated navigation prose must give way before measured evidence.
        # Keep source/recipe hashes, exact-parent bindings and all required IDs.
        targets = list(payload["evidence"]) + [r.get("experiment", {}) for r in payload["research_results"]]
        targets.append(payload.get("latest_execution_failure") or {})
        for target in targets:
            missing = target.get("recipe_missing") or {}
            if missing.get("use_exact_parent_override"):
                missing["instruction"] = "Copy parent_id with overrides; never reconstruct defaults."
            elif str(missing.get("reason", "")).startswith("failed_"):
                missing["instruction"] = "Failed trial omitted; cannot serve as an override parent."
        if required:
            key = "role_request" if "role_request" in payload else "request"
            payload[key] = "Review required IDs with exact facts; explain negatives and uncertainty. No new experiments or tools."
            required["instruction"] = "List each required ID, cite a delivered fact, explain its outcome."
        else:
            payload["request"] = "Choose one affordable experiment or tool. Cite delivered facts, copy exact parents, respect budgets."
    while size(payload) > maximum and payload["observed_facts"]:
        removable = next((i for i in range(len(payload["observed_facts"]) - 1, -1, -1)
                          if payload["observed_facts"][i].get("fact_id") not in protected), None)
        if removable is None:
            break
        payload["observed_facts"].pop(removable)
    options = payload.get("decision_options")
    if isinstance(options, dict):
        # Review packs a planning envelope again. Reconcile references after
        # every packing pass, not just when its initial hints were constructed.
        delivered = {fact["fact_id"] for fact in payload["observed_facts"]}
        for item in options.get("items", []):
            prior = item.get("delivered_fact_ids", [])
            item["delivered_fact_ids"] = [fact for fact in prior if fact in delivered]
            item["omitted_fact_ids"] = item.get("omitted_fact_ids", 0) + len(prior) - len(item["delivered_fact_ids"])
            item["evidence_available"] = bool(item["delivered_fact_ids"])
            if not item["evidence_available"]:
                item["options"] = ["inspect", "retain_baseline"]
    return payload
