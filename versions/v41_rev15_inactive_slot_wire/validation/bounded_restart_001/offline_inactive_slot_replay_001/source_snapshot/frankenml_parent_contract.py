"""Read-only request-local learner capabilities, bound to visible recipes.

This projection neither resolves a proposal nor changes admission. In particular,
current_recipe_applicable is a description of the unchanged parent, not a ban on
joint compatible overrides. Failed or unseen rows never become editable parents.
"""
from __future__ import annotations
import copy
import hashlib
import json
import math

CATALOGUE_SCOPE = "Read-only completed primary execution identities, not proposals or quality claims"


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _sha(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _recipe(value):
    from frankenml_context import RECIPE_KEYS
    if not isinstance(value, dict) or not isinstance(value.get("family"), str):
        raise ValueError("Visible parent recipe has no exact learner family")
    if not isinstance(value.get("params"), dict) or not isinstance(value.get("features"), dict):
        raise ValueError("Visible parent recipe is incomplete")
    result = {k: copy.deepcopy(v) for k, v in value.items() if k in RECIPE_KEYS}
    # measured_recipe intentionally represents generated source by exact hash.
    if isinstance(result.get("feature_code"), str):
        digest = hashlib.sha256(result.pop("feature_code").encode()).hexdigest()
        if result.get("feature_code_sha256", digest) != digest:
            raise ValueError("Conflicting visible parent generated-source identity")
        result["feature_code_sha256"] = digest
        result.pop("feature_request", None)
    _json(result)
    return result


def _executor_parameters(family):
    from frankenml_search import PARAMS
    from frankenml_models import _ALLOWED
    from frankenml_special_models import _PARAMS
    executor = {**_ALLOWED, **_PARAMS}
    if family not in PARAMS or family not in executor:
        raise ValueError("Visible parent family lacks an executable parameter contract")
    if set(PARAMS[family]) != set(executor[family]):
        raise ValueError("Parent capability parser/executor parameter registry drift: " + family)
    return sorted(PARAMS[family])


def build_parent_capabilities(payload):
    """Project only complete recipes in designated measured context carriers.

    The measured catalogue is produced from successful complete primary fits.
    Compact evidence/inspection records must explicitly say status=ok and carry
    a finite measured score. Raw claims, rejected proposals, queued recipes and
    arbitrary nested mappings are deliberately not searched.
    """
    from frankenml_candidates import validate_candidate_semantics, ENSEMBLE_BASE_FAMILIES
    from frankenml_transfer_tools import TRANSFER_FAMILIES
    if not isinstance(payload, dict):
        raise ValueError("Parent capabilities require an object payload")
    task = payload.get("task", {})
    if not isinstance(task, dict):
        raise ValueError("Parent capabilities require an object task")
    task_type, metric = task.get("task_type"), task.get("metric")
    sources, unavailable, noneditable = {}, set(), set()

    def add(identifier, value, path, authority):
        if not isinstance(identifier, str) or not identifier:
            raise ValueError("Visible measured recipe has no trial identity")
        if isinstance(value, dict) and value.get("family") == "llm_ensemble":
            noneditable.add(identifier)
            return
        recipe = _recipe(value)
        source = {"path": path, "sha256": _sha(value)}
        choices = sources.setdefault(identifier, {})
        if any(old["recipe"]["family"] != recipe["family"] for old in choices.values()):
            raise ValueError("Conflicting visible learner family for parent " + identifier)
        old = choices.get(authority)
        if old is not None:
            if old["recipe"] != recipe:
                raise ValueError("Conflicting same-authority visible recipes for parent " + identifier)
            if source not in old["sources"]:
                old["sources"].append(source)
        else:
            choices[authority] = {"recipe": recipe, "sources": [source]}

    catalogue = payload.get("measured_recipe_catalogue")
    catalogue_state = "not_supplied"
    if catalogue is not None:
        if (not isinstance(catalogue, dict) or catalogue.get("scope") != CATALOGUE_SCOPE
                or not isinstance(catalogue.get("entries"), list)):
            raise ValueError("Unknown measured recipe catalogue contract")
        catalogue_state = "visible"
        for index, entry in enumerate(catalogue["entries"]):
            if not isinstance(entry, dict):
                raise ValueError("Invalid measured recipe catalogue entry")
            add(entry.get("trial_id"), entry.get("effective_config"),
                f"measured_recipe_catalogue.entries[{index}].effective_config", "worker_effective")
        values = catalogue.get("unavailable_trial_ids", [])
        if not isinstance(values, list) or any(not isinstance(v, str) for v in values):
            raise ValueError("Invalid unavailable measured recipe identities")
        unavailable.update(values)
    elif "measured_recipe_catalogue" in payload.get("context_omissions", {}):
        catalogue_state = "explicitly_omitted"

    def record(row, path):
        if not isinstance(row, dict):
            return
        identifier = row.get("trial_id")
        if row.get("status") != "ok" or not _finite(row.get("score")):
            return
        from frankenml_submission_state import fit_capacity_incomplete
        if (row.get("purpose") not in {None, "primary", "primary_search"}
                or row.get("training_completed") is False
                or fit_capacity_incomplete(row.get("metadata") or {})):
            if isinstance(identifier, str): unavailable.add(identifier)
            return
        if row.get("recipe_complete") is False or row.get("recipe_missing"):
            if isinstance(identifier, str): unavailable.add(identifier)
            return
        candidate = row.get("candidate")
        if candidate is None:
            if isinstance(identifier, str): unavailable.add(identifier)
            return
        if isinstance(row.get("effective_config"), dict):
            add(identifier, row["effective_config"], path + ".effective_config", "worker_effective")
        else:
            authority = ("requested_candidate" if row.get("recipe_basis") == "requested_candidate"
                         else "visible_measured_recipe")
            add(identifier, candidate, path + ".candidate", authority)

    for key in ("evidence", "parents", "recent_experiments"):
        values = payload.get(key, [])
        if not isinstance(values, list):
            raise ValueError("Invalid measured parent carrier: " + key)
        for index, row in enumerate(values): record(row, f"{key}[{index}]")
    results = payload.get("research_results", [])
    if not isinstance(results, list):
        raise ValueError("Invalid research results carrier")
    for index, result in enumerate(results):
        if isinstance(result, dict):
            for key in ("experiment", "parent"):
                record(result.get(key), f"research_results[{index}].{key}")
    if set(sources) & noneditable:
        raise ValueError("Conflicting ordinary and ensemble parent identities")

    families, parents, states, source_bindings = {}, {}, {}, []
    for identifier in sorted(sources):
        choices = sources[identifier]
        authority = next(key for key in ("worker_effective", "visible_measured_recipe", "requested_candidate") if key in choices)
        chosen = choices[authority]
        recipe = chosen["recipe"]
        family = recipe["family"]
        if family not in families:
            keys = _executor_parameters(family)
            families[family] = {"parameter_registry_sha256": _sha(keys),
                "parameter_keys_ref": "response_constraints.family_params_allowed_keys." + family,
                "residual_loss": {"family_supported": "residual_loss" in keys,
                    "values": ["squared", "fair"] if "residual_loss" in keys else [],
                    "joint_compatible_overrides_may_enable_fair": "residual_loss" in keys and task_type == "regression" and metric == "rmse"},
                "family_transfer_source_family_supported": family in ENSEMBLE_BASE_FAMILIES}
            delivered_keys = payload.get("response_constraints", {}).get("family_params_allowed_keys")
            if delivered_keys is not None:
                if not isinstance(delivered_keys, dict) or delivered_keys.get(family) != keys:
                    raise ValueError("Delivered family parameter reference differs from executor registry: " + family)
            else:
                # A standalone caller has no shared map to reference. Make
                # the source-derived list explicit instead of a dangling ref.
                families[family]["parameter_keys"] = keys
                families[family]["parameter_keys_ref"] = "families." + family + ".parameter_keys"
        supported = families[family]["residual_loss"]["family_supported"]
        history = recipe["features"].get("temporal_history")
        baseline = history.get("residual_baseline", "") if isinstance(history, dict) else ""
        transform = recipe.get("target_transform", "none")
        current_fair = False
        if supported:
            proposed = copy.deepcopy(recipe)
            proposed["params"]["residual_loss"] = "fair"
            if task_type is None or metric is None:
                current_fair = False
            else:
                try:
                    validate_candidate_semantics(proposed, task_type=task_type, metric=metric)
                    current_fair = True
                except (ValueError, TypeError):
                    current_fair = False
        state = {"target_transform": transform, "target_transform_explicit": "target_transform" in recipe,
            "temporal_history_present": bool(history), "residual_baseline": baseline}
        state_id = next((key for key, value in states.items() if value == state), None)
        if state_id is None:
            state_id = "state_" + str(len(states))
            states[state_id] = state
        source_bindings.append({"parent_id": identifier, "authority": authority, "bindings": chosen["sources"]})
        parents[identifier] = {"family": family, "state_ref": state_id,
            "recipe_sha256": _sha(recipe), "source_paths": [v["path"] for v in chosen["sources"]],
            "fair_current_recipe_applicable": current_fair}
    return {"schema_version": 1,
        "scope": "Request-local read-only capability projection, not a recipe, measured fact, execution approval or quality decision",
        "task": {"task_type": task_type, "metric": metric},
        "parents": parents, "families": families, "states": states,
        "source_bindings_sha256": _sha(source_bindings),
        "source_binding_format": "SHA256 of canonical sorted compact JSON list, ordered by parent_id: {parent_id,authority,bindings:[{path,sha256_of_full_visible_source_value}]}. Per-parent recipe_sha256 separately binds its exact recipe projection; source_paths resolve in this delivered payload.",
        "parameter_registry_scope": "Every referenced family key list was compared with both parser and executor allowlists; mismatch fails locally. Families are indexed by parents[trial_id].family; states by state_ref.",
        "constraints": {"fair_residual": {"family": "lightgbm", "task_type": "regression",
            "metric": "rmse", "target_transform": "none", "residual_baseline": ["mean", "last_mean"],
            "scope": "Data-free prerequisites only; column, resource, split and all quality guards still apply"}},
        "interpretation": "Worker-effective identity takes precedence over a separately supplied requested recipe; different normalization stages are not falsely equated. family_supported=false cannot be fixed by child overrides. Current applicability describes the unchanged parent; a joint explicit target/baseline change can be valid. No value is silently deleted or changed.",
        "family_transfer": {"tool": "propose_family_transfer", "target_families": sorted(TRANSFER_FAMILIES),
            "params": "Complete target-family parameter object; do not copy unsupported source-family controls",
            "representation": "Existing tool preserves the source representation; incompatible target/loss combinations still reject",
            "eligibility": "Subject to current tool budget and unchanged successful-primary/source/ancestry checks; this table does not prove eligibility",
            "automatic_family_switch": False},
        "coverage": {"measured_catalogue_state": catalogue_state,
            "visible_complete_parent_count": len(parents),
            "unavailable_trial_ids": sorted(unavailable - set(parents)),
            "noneditable_ensemble_ids": sorted(noneditable),
            "unlisted_identity_meaning": "Not established by this payload; inspect its saved recipe, never infer absent configuration or capability"}}


def assert_parent_capabilities(payload, contract):
    """Check exact source-derived equality after packing, before HTTP."""
    if build_parent_capabilities(payload) != contract:
        raise ValueError("Request-local parent capabilities no longer match delivered recipes")
