"""Exact V30 rev1 JSON-only ensemble admission supplement.

Frozen V27/V29 provenance and fit validators are rerun in private namespaces.
No old error is waived: weak component quality is allowed by the V30 policy,
while the selected whole recipe must supply its own measured paired evidence.
No production imports, arrays, models, predictions, labels or network access.
"""
from __future__ import annotations

import ast
import builtins
import copy
import hashlib
import importlib.util
import math
from pathlib import Path
import re

try:
    from . import audit_v29_tools as prior
except ImportError:
    import audit_v29_tools as prior

V30_ARCHIVE_SHA256 = "d26357c67e1a90a4ec03757f56146088b4162c901fd7d6d3546e5975c2349542"
V29_AUDITOR_SHA256 = "b4514abd474b3fe186f0e923e61cd688125365a9055563ae6087e8ab95066549"
LEGACY_AUDITOR_SHA256 = "2b434976eef96b4a5ebed7bf9d57106e0c963853f9bd1abc44902e6c23a8f98f"
sha, exact, finite = prior.sha, prior.exact, prior.finite
SCOPE = "saved V30 rev1 inner metadata; whole-recipe admission, no external or causal quality claim"
_COMPACT_READERS = {
    "legacy_adapter.py": ("2a4423a7e0de0a7d0c399a47d4623a83f1f0e3d1671431b21b0074cd63572958", 1),
    "audit_v27_failure_feedback.py": ("6e4aa114fa24f7fad148663ccd8bb10f590bb1a4c055906c6371e28cc127c7a8", 1),
    "audit_v28_integrity.py": ("26afe18c0a8ebe74dc62bf890ffe9e23f9c7d2b35c4d03f577191f1fc889ec47", 1),
}
_V20_ADAPTER_SHA256 = "1b42613acb2651de0eaf12cfab7b27612e3472e019073cab73db8891a153a751"
_RESEARCH_ADAPTER_SHA256 = "7f39d1c94ffddcb252c8701b5db9924ef006cfd12c69075edd2e5f865a703010"


def _require(value, reason):
    if not value:
        raise ValueError(reason)


def _private(path, expected, name, *, compact_sites=0, import_overrides=None):
    path = Path(path)
    _require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, "frozen_auditor_source_changed")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    if import_overrides:
        def private_import(name, *args, **kwargs):
            return import_overrides[name] if name in import_overrides else builtins.__import__(name, *args, **kwargs)
        module.__dict__["__builtins__"] = {**vars(builtins), "__import__": private_import}
    tree = ast.parse(path.read_text(), filename=str(path))
    sites = 0
    if compact_sites:
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == "json"
                    and node.func.attr == "dumps" and len(node.args) == 1
                    and isinstance(node.args[0], ast.Name) and node.args[0].id == "payload"
                    and {item.arg for item in node.keywords} in ({"ensure_ascii"}, {"ensure_ascii", "allow_nan"})
                    and all(isinstance(item.value, ast.Constant) and item.value.value is False for item in node.keywords)):
                node.keywords.append(ast.keyword(arg="separators", value=ast.Tuple(
                    elts=[ast.Constant(","), ast.Constant(":")], ctx=ast.Load())))
                sites += 1
        _require(sites == compact_sites, "unexpected_compact_payload_digest_sites")
    exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), module.__dict__)
    return module


def _legacy():
    _require(hashlib.sha256(Path(prior.__file__).read_bytes()).hexdigest() == V29_AUDITOR_SHA256,
             "frozen_v29_auditor_source_changed")
    feedback_path = Path(__file__).with_name("audit_v27_failure_feedback.py")
    feedback = compact_payload_module(feedback_path, archive_sha256=V30_ARCHIVE_SHA256)
    module = _private(prior.previous.__file__, LEGACY_AUDITOR_SHA256, "_v30_private_v27", compact_sites=2,
        import_overrides={"audit_v27_failure_feedback": feedback})
    module.BASES |= {"tabm"}
    module.LOCK_COUNTS |= {"tabm"}
    return module


def compact_payload_module(module_or_path, *, archive_sha256):
    """Private source-pinned reader: change only exact json.dumps(payload) sites.

    Returns a fresh module. No shared json object, sys.modules entry or caller
    module is mutated. Sorted recipe/fact hashes and all checks remain exact.
    The runner can use this for its bounded-failure and bounded-prose readers.
    """
    _require(archive_sha256 == V30_ARCHIVE_SHA256, "compact wire audit requires the exact V30 rev1 archive")
    path = Path(getattr(module_or_path, "__file__", module_or_path))
    if path.name == "v20_adapter.py":
        legacy = compact_payload_module(path.with_name("legacy_adapter.py"), archive_sha256=archive_sha256)
        research = _private(path.with_name("research_adapter.py"), _RESEARCH_ADAPTER_SHA256, "_v30_private_research")
        return _private(path, _V20_ADAPTER_SHA256, "_v30_private_v20",
            import_overrides={"legacy_adapter": legacy, "research_adapter": research})
    _require(path.name in _COMPACT_READERS, "unsupported_compact_payload_reader")
    digest, sites = _COMPACT_READERS[path.name]
    return _private(path, digest, "_v30_compact_" + path.stem, compact_sites=sites)


def _validity(row):
    """Typed failures, including failed secondary fits; never free-text guesses."""
    for source in (row, row.get("metadata") or {}):
        _require(isinstance(source, dict), "malformed_execution_metadata")
        _require((source.get("validity") or {}).get("valid") is not False, "explicit_invalid_execution")
        for key in ("data_leakage_detected", "target_leakage_detected", "confirmation_labels_used_for_fit",
                    "primary_validation_labels_used_for_fit", "outer_labels_used_for_fit"):
            _require(source.get(key) is not True, key)
        for key in ("isolation", "feature_isolation"):
            isolation = source.get(key) or {}
            _require(isinstance(isolation, dict), "malformed_isolation")
            _require(not any(isolation.get(flag) is False for flag in ("sandboxed", "filesystem_isolated",
                "network_isolated", "filesystem_denied", "network_denied")), "invalid_isolation")
            _require(isolation.get("input_contains_labels") is not True, "generated_features_received_labels")


def _lineage(identity, trials, decisions):
    errors = []
    lineage = prior._ancestry(identity, trials, errors)
    _require(not errors, "missing_or_cyclic_ancestry")
    for key in lineage:
        row = trials[key]; candidate = row["candidate"]
        _require(row.get("origin", candidate.get("origin")) in {"builtin", "llm"}, "unknown_ancestry_origin")
        refs, parent = candidate.get("reference_ids", []), candidate.get("parent_id")
        _require(isinstance(refs, list) and all(isinstance(ref, str) and ref for ref in refs)
            and (parent is None or isinstance(parent, str) and parent), "malformed_ancestry")
        _validity(row)
        receipt = decisions.get("recipes", {}).get(decisions.get("trials", {}).get(key), {})
        _require(receipt and receipt.get("fatal_validity_failure") is not True
            and receipt.get("validity_state") != "invalid", "ancestor_missing_decision_or_fatally_invalid")
    return lineage


def _components(row, trials, decisions, legacy):
    spec = row["candidate"]["ensemble"]
    ids = [member["trial_id"] for member in spec["members"]]
    _require([row["candidate"].get("parent_id"), *row["candidate"].get("reference_ids", [])] == ids,
             "ensemble_ancestry_member_mismatch")
    members = []
    for member in spec["members"]:
        original = legacy._locked_member(member, trials)
        _require(isinstance(original.get("split_hash"), str) and original["split_hash"]
            and original["split_hash"] == row.get("split_hash"), "component_primary_split_mismatch")
        ancestry = _lineage(member["trial_id"], trials, decisions)
        if member["recipe"].get("feature_code"):
            isolation = original.get("feature_isolation") or {}
            _require(isolation.get("filesystem_denied") is True and isolation.get("network_denied") is True
                and isolation.get("input_contains_labels") is False, "generated_component_isolation_unverified")
        receipt = decisions["recipes"][decisions["trials"][member["trial_id"]]]
        members.append({"trial_id": member["trial_id"], "locked_recipe_sha256": sha(member["recipe"]),
            "verified_ancestor_ids": ancestry, "standalone_eligible": receipt.get("eligible_for_final_comparison"),
            "standalone_admission_state": receipt.get("admission_state"),
            "standalone_code_ablation_state": receipt.get("code_ablation_state")})
    return members


def _pair(result, candidate, anchor, hashes, metric, source, *, ablation=False):
    """Recompute canonical paired gain from exact saved physical fit receipts.

    The existing research auditor also checks these identities; this explicit
    positive proof prevents a claimed decision_state pass authorizing a recipe.
    V30's engine invokes the default zero deterioration/strict positive policy.
    """
    _require(result.get("status") == "ok" and result.get("budget_stopped_before_fold") is None,
             "incomplete_paired_comparison")
    action, plan = result.get("action") or {}, result.get("validation_plan") or {}
    tool = "ablate_feature_code" if ablation else "validate_recipe_pair"
    _require(result.get("tool") == action.get("tool") == tool
        and action.get("trial_id") == candidate["trial_id"], "comparison_identity_mismatch")
    if ablation:
        expected = copy.deepcopy(candidate["candidate"])
        for key in ("feature_code", "feature_code_sha256", "feature_request"):
            expected.pop(key, None)
        _require(candidate["candidate"].get("feature_code") and exact(result.get("baseline_recipe"), expected)
            and exact(result.get("candidate_recipe"), candidate["candidate"])
            and result.get("candidate_record_sha256") == sha(candidate), "ablation_recipe_identity_mismatch")
        anchor = {"candidate": expected, "effective_config": {k: v for k, v in candidate["effective_config"].items()
            if k != "feature_code_sha256"}}
    else:
        _require(action.get("baseline_trial_id") == anchor["trial_id"], "noncanonical_comparator")
    _require(plan.get("available") is not False and type(plan.get("folds_created")) is int
        and plan["folds_created"] == len(hashes) > 0, "incomplete_canonical_plan")
    if "folds" in action:
        _require(action["folds"] == len(hashes) == plan.get("requested_folds")
            and plan.get("requested_folds_complete") is not False, "incomplete_requested_folds")
    sides = []
    for side, original in (("candidate", candidate), ("baseline", anchor)):
        rows = result.get("evaluations", {}).get(side)
        _require(isinstance(rows, list) and len(rows) == len(hashes), "missing_paired_fits")
        mapped = {}
        for row in rows:
            fold, fit_id, identity = row.get("fold_id"), row.get("fit_trial_id"), row.get("execution_identity")
            _require(isinstance(fold, str) and fold and fold not in mapped and isinstance(fit_id, str)
                and fit_id and "/" not in fit_id and "\\" not in fit_id, "invalid_fit_identity")
            _validity(row)
            _require(row.get("status") == "ok" and finite(row.get("score")) and row.get("metric") == metric
                and isinstance(identity, dict) and row.get("execution_identity_sha256") == sha(identity)
                and identity.get("split_hash") == row.get("split_hash")
                and isinstance(original.get("effective_config"), dict)
                and exact(identity.get("recipe"), original["effective_config"]), "paired_execution_identity_mismatch")
            _require(finite(identity.get("time_cap_seconds")) and identity["time_cap_seconds"] > 0
                and all(type(identity.get(k)) is int and identity[k] >= low
                        for k, low in (("seed", 0), ("threads", 1), ("memory_mb", 1))), "invalid_paired_resources")
            fit = source.read("research_fits/" + fit_id + "/evidence.json", {})
            _validity(fit)
            _require(fit.get("trial_id") == fit_id and fit.get("purpose") == "secondary_validation"
                and fit.get("worker_started") is True and fit.get("training_completed") is True
                and all(exact(fit.get(k), row.get(k)) for k in ("status", "score", "split_hash"))
                and exact(fit.get("candidate"), original["candidate"])
                and exact(fit.get("effective_config"), identity["recipe"])
                and all(exact(fit.get("execution_settings", {}).get(k), identity.get(k))
                    for k in ("seed", "threads", "memory_mb", "time_cap_seconds")), "physical_paired_fit_unverified")
            mapped[fold] = row
        _require(sorted(row["split_hash"] for row in rows) == sorted(hashes), "noncanonical_split_hashes")
        sides.append(mapped)
    _require(sides[0].keys() == sides[1].keys(), "unpaired_fold_ids")
    gains, scales = [], []
    summary = (result.get("diagnostics") or {}).get("validation_audit", {})
    _require(summary.get("available") is not False and summary.get("paired_folds") == len(hashes), "incomplete_pair_summary")
    reported = {row.get("fold_id"): row for row in summary.get("folds", [])}
    _require(len(reported) == len(hashes) and set(reported) == set(sides[0]), "invalid_summary_folds")
    for fold in sides[0]:
        left, right = sides[0][fold], sides[1][fold]
        _require(exact({k: v for k, v in left["execution_identity"].items() if k != "recipe"},
                       {k: v for k, v in right["execution_identity"].items() if k != "recipe"}), "unmatched_resources_or_split")
        gain = (-1 if metric in prior.MINIMIZE else 1) * (left["score"] - right["score"])
        scale = max(abs(right["score"]), 1e-12) if metric in prior.MINIMIZE else 1.
        _require(finite(reported[fold].get("utility_gain"))
            and math.isclose(reported[fold]["utility_gain"], gain, rel_tol=1e-9, abs_tol=1e-12)
            and reported[fold].get("split_hash") == left["split_hash"], "summary_gain_mismatch")
        gains.append(gain); scales.append(scale)
    passed = all(g >= -1e-12 * scale for g, scale in zip(gains, scales)) and math.fsum(gains) > 1e-12 * math.fsum(scales)
    return {"research_id": result["trial_id"], "source_sha256": sha(result), "passed": passed,
        "split_hashes": sorted(hashes), "mean_utility_gain": math.fsum(gains) / len(gains),
        "scope": "canonical adaptive paired metadata; not independent confirmation or causal attribution"}


def _admission(path, legacy):
    source = prior.Evidence(path); errors = source.errors
    trials = prior._index(source.read("trials.json", []), "trial", errors)
    results = source.read("research_results.json", [])
    state = source.read("decision_state.json", {})
    selection = source.read("selection.json", {})
    report = source.read("report.json", {})
    publication = source.read("submission_state.json", {})
    for event in source.read("llm_events.jsonl", []):
        if event.get("event") == "request" and (type(event.get("call")) is not int or event["call"] < 1
                or any(not isinstance(event.get(key), str) or re.fullmatch("[0-9a-f]{64}", event[key]) is None
                       for key in ("request_sha256", "payload_sha256"))):
            errors.append({"reason": "malformed_wire_request_identity", "call": event.get("call")})
    context = state.get("admission_context") or {}
    anchor_id, hashes = context.get("anchor_trial_id"), context.get("split_hashes", [])
    guard = selection.get("selection_guard", (report.get("selection") or {}).get("selection_guard", {}))
    selected_ids = {row.get("trial_id") for row in publication.get("members", [])}
    eligible_ids = set(guard.get("eligible_trial_ids", [])) | selected_ids
    verified, components = [], []
    for row in trials.values():
        identifier = row["trial_id"]
        try:
            if row.get("candidate", {}).get("family") == "llm_ensemble" and row.get("status") == "ok":
                components.append({"trial_id": identifier, "members": _components(row, trials, state, legacy),
                    "standalone_quality_required": False, "whole_recipe_validation_required": True})
            if identifier not in eligible_ids:
                continue
            _lineage(identifier, trials, state)
            receipt = state.get("recipes", {}).get(state.get("trials", {}).get(identifier), {})
            _require(receipt.get("eligible_for_final_comparison") is True, "selected_or_eligible_recipe_not_admitted")
            if identifier == anchor_id:
                continue
            anchor = trials.get(anchor_id, {})
            _require(anchor.get("status") == "ok" and finite(anchor.get("score"))
                and anchor.get("split_hash") == row.get("split_hash")
                and isinstance(hashes, list) and 1 <= len(hashes) <= 5 and len(set(hashes)) == len(hashes)
                and all(isinstance(value, str) and value for value in hashes), "missing_canonical_admission_context")
            _require(all(value == 0 and type(value) in (int, float) for value in context.get("validation_policy", {}).values()),
                     "unexpected_release_admission_margins")
            metric = state.get("task_context", {}).get("metric")
            _require(isinstance(metric, str) and metric, "missing_admission_metric")
            proofs = []
            for ablation in (False, True) if row["candidate"].get("feature_code") else (False,):
                ids = receipt.get("ablation_research_ids" if ablation else "admission_research_ids", [])
                matched = [result for result in results if result.get("trial_id") in ids]
                _require(ids and len(matched) == len(set(ids)), "missing_own_measured_admission")
                current = [_pair(result, row, anchor, hashes, metric, source, ablation=ablation) for result in matched]
                _require(all(proof["passed"] for proof in current), "rejected_or_conflicting_own_admission")
                proofs.extend(current)
            verified.append({"trial_id": identifier, "measured_pairs": proofs})
        except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
            errors.append({"reason": "v30_recipe_admission", "trial_id": identifier, "detail": str(exc)})
    if selected_ids - {anchor_id}:
        decision = guard.get("decision") or {}
        if guard.get("confirmation_used_for_search") is not False or decision.get("accepted") is not True:
            errors.append({"reason": "selected_challenger_without_final_guard_acceptance"})
        if not selected_ids <= {row.get("trial_id") for row in guard.get("proposal_members", [])}:
            errors.append({"reason": "selected_challenger_not_locked_proposal"})
    # Explicit invalid secondary evidence cannot be hidden behind a benign
    # claimed state or another positive comparison of the same recipe.
    ancestry = set()
    for row in components:
        for member in row["members"]:
            ancestry.update(member["verified_ancestor_ids"])
    for result in results:
        if result.get("action", {}).get("trial_id") not in ancestry | eligible_ids:
            continue
        try:
            for row in result.get("evaluations", {}).get("candidate", []):
                _validity(row)
        except (ValueError, TypeError, AttributeError) as exc:
            errors.append({"reason": "fatal_secondary_ancestry", "trial_id": result.get("trial_id"), "detail": str(exc)})
    return {"integrity": {"passed": not errors, "errors": errors}, "components": components,
        "verified_own_admission": verified, "source_hashes": source.hashes,
        "policy": "weak valid components may be trained; only an independently admitted whole recipe may reach final comparison",
        "limitations": ["Saved fit/decision metadata are checked, never private arrays or models.",
            "Confirmation acceptance is a saved guard receipt; its private-label arithmetic is not replayed."]}


def audit_run(path):
    """V29 trace shape plus V30 admission; fail closed on malformed metadata."""
    try:
        module = _private(prior.__file__, V29_AUDITOR_SHA256, "_v30_private_v29", compact_sites=1)
        module.previous = _legacy()
        result = module.audit_run(path)
        result["raw_before_v30_wire_extension"] = prior.audit_run(path)
        admission = _admission(path, _legacy())
        result["whole_recipe_admission"] = admission
        result["integrity"]["errors"].extend(admission["integrity"]["errors"])
        result["integrity"]["passed"] = not result["integrity"]["errors"]
        result["v30_archive_policy_sha256"] = V30_ARCHIVE_SHA256
        result["auditor_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        result["limitations"] = [value for value in result.get("limitations", []) if not value.startswith("Outer comparisons require")]
        result["limitations"].append("External evaluation belongs to the separately frozen runner barrier; this auditor never opens outer files.")
        return result
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, RecursionError) as exc:
        return {"scope": SCOPE, "integrity": {"passed": False,
            "errors": [{"reason": "v30_audit_schema_or_dependency_failure", "detail": str(exc)}]}}


def audit_ensembles(path, *, archive_sha256, raw_audit=None):
    """Exact-release adapter. Never remove legacy provenance or repair errors."""
    _require(archive_sha256 == V30_ARCHIVE_SHA256, "V30 audit requires the exact frozen V30 rev1 archive")
    legacy = _legacy()
    raw = prior.previous.audit_run(path) if raw_audit is None else copy.deepcopy(raw_audit)
    adapted = legacy.audit_run(path)
    admission = _admission(path, legacy)
    adapted["raw_before_v30_extension"] = raw
    adapted["whole_recipe_admission"] = admission
    adapted["integrity"]["errors"].extend(admission["integrity"]["errors"])
    adapted["integrity"]["passed"] = not adapted["integrity"]["errors"]
    adapted["v30_extension"] = {"archive_sha256": archive_sha256,
        "legacy_auditor_sha256": LEGACY_AUDITOR_SHA256, "added_base_families": ["tabm"],
        "wire_payload_serialization": "ensure_ascii=False,separators=(',',':'); exact pinned AST sites only",
        "removed_legacy_errors": [], "adapter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    return adapted
