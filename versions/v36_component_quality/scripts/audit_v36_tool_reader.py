"""V32 exact-release, JSON-only tool/proposal audit.

The frozen V30 whole-recipe admission and V29/V27 evidence validators run in
private source-pinned namespaces. One declared no-op normalization is added:
disabled cleaning may disappear only with a recomputed raw/resolved/normalized
receipt and matching provider request/index. Family transfer has its own proof.
No production imports, model execution, arrays, labels or network access.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import re

# Bound by the release builder before this auditor/protocol is frozen. The
# unbuilt placeholder deliberately cannot authorize a run.
V32_ARCHIVE_SHA256 = '1a3fe5fe4906dcac0a24189046eb629aa952f6481be81f05dc597b5926ee1a54'
V30_AUDITOR_SHA256 = "7102f503cf8ed5ab6b8afb27ad9e7ea8f2975beb2d1c44b28b0daf9d7b1b87aa"
RESEARCH_REPLAY_SHA256 = "7f39d1c94ffddcb252c8701b5db9924ef006cfd12c69075edd2e5f865a703010"
RESOURCE_CONTRACT_SHA256 = '10cc17935909ca8c82ee755eac77bc23c022a8519736bac2ad292a01f59cd51f'


def _load_resource_contract():
    path = Path(__file__).with_name("resource_contract.py")
    if hashlib.sha256(path.read_bytes()).hexdigest() != RESOURCE_CONTRACT_SHA256:
        raise ValueError("physical_resource_contract_changed")
    spec = importlib.util.spec_from_file_location("_v36_pinned_resource_contract", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


resource_contract = _load_resource_contract()
previous = resource_contract.load_pinned_v30_reader()
SCOPE = "saved V36 inner metadata; no external metrics or causal quality claims"
_RECIPE_KEYS = {"family", "params", "features", "target_transform", "class_weight_power",
    "max_class_weight", "feature_code", "feature_code_sha256", "feature_request", "cleaning"}
_REPRESENTATION_KEYS = {"features", "cleaning", "target_transform", "class_weight_power",
    "max_class_weight", "feature_code", "feature_code_sha256"}
_ACTION_KEYS = {"tool", "source_trial_id", "family", "params", "reason", "evidence_claims"}
_TRANSFER_SOURCE_FAMILIES = {"catboost", "lightgbm", "xgboost", "extra_trees", "histgb", "linear",
    "tabm", "gaussian_nb", "linear_svm", "knn"}


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def canonical_sha(value, *, ensure_ascii=False):
    return hashlib.sha256(json.dumps(value, ensure_ascii=ensure_ascii, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _bound_archive(archive_sha256):
    value = V32_ARCHIVE_SHA256 if archive_sha256 is None else archive_sha256
    _require(isinstance(V32_ARCHIVE_SHA256, str) and re.fullmatch(r"[a-f0-9]{64}", V32_ARCHIVE_SHA256)
        and value == V32_ARCHIVE_SHA256, "audit_requires_exact_built_V32_archive")
    return value


def _readers(archive_sha256):
    archive_sha256 = _bound_archive(archive_sha256)
    # Override only the exact-release discriminator in this fresh namespace.
    # All legacy source hashes, AST sites, recipes and guard checks stay fixed.
    base = previous._private(previous.__file__, V30_AUDITOR_SHA256, "_v32_pinned_v30")
    base.V30_ARCHIVE_SHA256 = archive_sha256
    modern = base._private(base.prior.__file__, base.V29_AUDITOR_SHA256,
        "_v32_pinned_v29", compact_sites=1)
    legacy = base._legacy()
    modern.previous = legacy
    _require(hashlib.sha256(Path(resource_contract.__file__).read_bytes()).hexdigest()
        == RESOURCE_CONTRACT_SHA256, "physical_resource_contract_changed")
    resource_contract.install_pair_reader(base)
    return base, modern, legacy


def compact_payload_module(module_or_path, *, archive_sha256):
    base, _, _ = _readers(archive_sha256)
    return base.compact_payload_module(module_or_path, archive_sha256=archive_sha256)


def _resolved_recipe(raw, trials, prior):
    if isinstance(raw.get("overrides"), dict):
        parent = trials.get(raw.get("parent_id"), {}).get("candidate")
        _require(isinstance(parent, dict), "normalization_parent_missing")
        # A code replacement/deletion has a separate provenance route. This
        # supplement cannot authorize it or guess its generated source.
        _require(not ({"feature_code", "feature_code_sha256", "feature_request"} & set(raw["overrides"])),
                 "normalization_code_change_requires_separate_proof")
        return prior._merge({key: value for key, value in parent.items() if key in _RECIPE_KEYS}, raw["overrides"])
    _require(raw.get("parent_id") is None, "normalization_child_requires_overrides")
    return {key: value for key, value in raw.items() if key in _RECIPE_KEYS}


def _normalization_match(raw, accepted, trials, events, modern):
    """Strict legacy match first, otherwise exactly one bound no-op omission."""
    if modern._strict_intent_matches(raw, accepted, trials):
        return True
    try:
        _require(isinstance(raw, dict) and isinstance(accepted, dict), "malformed_normalization_recipe")
        _require(raw.get("parent_id") == accepted.get("parent_id")
            and modern.exact(raw.get("evidence_claims", []), accepted.get("evidence_claims", [])),
            "normalization_changed_ancestry_or_claims")
        receipt = accepted.get("proposal_provenance")
        audit = accepted.get("evidence_audit")
        _require(isinstance(receipt, dict) and isinstance(audit, dict), "missing_normalization_receipt")
        _require(receipt.get("schema_version") == 1 and receipt.get("stage") == "planner_acceptance_before_queue",
                 "wrong_normalization_stage")
        _require(receipt.get("call") == audit.get("call") and receipt.get("request_sha256") == audit.get("request_sha256"),
                 "normalization_request_identity_mismatch")
        _require(receipt.get("raw_parent_id") == raw.get("parent_id"), "normalization_parent_identity_mismatch")
        _require(receipt.get("raw_proposal_sha256") == canonical_sha(raw), "normalization_raw_hash_mismatch")
        resolved = _resolved_recipe(raw, trials, modern)
        normalized = {key: value for key, value in accepted.items() if key in _RECIPE_KEYS}
        _require(receipt.get("resolved_recipe_sha256") == canonical_sha(resolved), "normalization_resolved_hash_mismatch")
        _require(receipt.get("normalized_recipe_sha256") == canonical_sha(normalized), "normalization_accepted_hash_mismatch")
        _require("cleaning" in resolved and "cleaning" not in normalized, "not_a_cleaning_omission")
        disabled = resolved["cleaning"]
        _require(disabled is None or modern.exact(disabled, {}) or modern.exact(disabled, {"method": "none"}),
                 "active_or_malformed_cleaning_cannot_disappear")
        expected = [{"path": "cleaning", "rule": "cleaning_disabled_omitted",
                     "source_value": disabled, "destination": "absent"}]
        _require(modern.exact(receipt.get("documented_normalizations"), expected), "undocumented_normalization")
        remaining = copy.deepcopy(resolved); remaining.pop("cleaning")
        # No arbitrary changed parameter, feature, weight, family, target or
        # inherited source is waived by the empty-cleaning exception.
        _require(remaining.get("family") == normalized.get("family") and modern.exact(normalized, remaining),
                 "other_requested_recipe_change")
        parsed, _, _ = modern._wire(audit, events)
        values = parsed.get("candidates") if isinstance(parsed, dict) else None
        index = receipt.get("proposal_index")
        _require(type(index) is int and isinstance(values, list) and 0 <= index < len(values)
            and modern.exact(values[index], raw), "normalization_response_index_mismatch")
        mirrors = [row for row in events if row.get("event") == "proposal_normalized"
                   and modern.exact(row.get("provenance"), receipt)]
        _require(len(mirrors) == 1, "normalization_event_missing_or_ambiguous")
        return True
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, RecursionError):
        return False


def _action_identity(action):
    return {key: copy.deepcopy(action[key]) for key in _ACTION_KEYS if key in action}


def _capacity_limited(value):
    if isinstance(value, dict):
        return (value.get("cooperative_deadline_reached") is True or value.get("fit_capacity_complete") is False
            or value.get("stop_reason") in {"deadline", "timeout", "time_budget_exhausted"}
            or any(_capacity_limited(child) for child in value.values()))
    return isinstance(value, list) and any(_capacity_limited(child) for child in value)


def _install_cache_pair_reader(base):
    """Adapt only metadata-equivalent canonical cache uses in a private reader.

    The frozen positive pair verifier still checks every score, split, resource,
    effective recipe, paired gain and guard. Source bytes are hashed unchanged.
    """
    strict_pair = base._pair
    base._v32_cache_proofs = []

    def pair(result, candidate, anchor, hashes, metric, source, *, ablation=False):
        contexts = {}
        baseline = anchor
        if ablation:
            recipe = copy.deepcopy(candidate["candidate"])
            for key in ("feature_code", "feature_code_sha256", "feature_request"):
                recipe.pop(key, None)
            baseline = {"candidate": recipe, "effective_config": {key: value
                for key, value in candidate["effective_config"].items() if key != "feature_code_sha256"}}
        for side, original in (("candidate", candidate), ("baseline", baseline)):
            for row in result.get("evaluations", {}).get(side, []):
                contexts.setdefault("research_fits/" + str(row.get("fit_trial_id")) + "/evidence.json", []).append((row, original))

        class Source:
            def __getattr__(self, name):
                return getattr(source, name)

            def read(self, relative, default):
                fit = source.read(relative, default)
                entries = contexts.get(relative)
                if not entries:
                    return fit
                row, original = entries.pop(0)
                # Every paired use, including the original physical dispatch,
                # must bind to exact unchanged source bytes before any cache
                # metadata-equivalence projection is considered.
                _require(row.get("source_record_sha256") == canonical_sha(fit),
                         "physical_source_record_hash_mismatch")
                if row.get("cached_fit") is not True:
                    return fit
                identity = row.get("execution_identity")
                _require(isinstance(identity, dict) and row.get("execution_identity_sha256") == canonical_sha(identity)
                    and row.get("source_record_sha256") == canonical_sha(fit), "cached_source_identity_or_hash_mismatch")
                _require((row.get("completion_evidence") or {}).get("complete") is True
                    and not _capacity_limited(row.get("completion_evidence", {}))
                    and not _capacity_limited(fit.get("metadata", {})), "cached_fit_capacity_incomplete")
                execution = fit.get("execution", {})
                _require(fit.get("status") == "ok" and fit.get("training_started") is True
                    and execution.get("status") == "ok" and type(execution.get("returncode")) is int
                    and execution["returncode"] == 0, "cached_fit_execution_unverified")
                actual, requested = fit.get("candidate"), original.get("candidate")
                _require(isinstance(actual, dict) and isinstance(requested, dict)
                    and base.exact({key: value for key, value in actual.items() if key in _RECIPE_KEYS | {"ensemble"}},
                                   {key: value for key, value in requested.items() if key in _RECIPE_KEYS | {"ensemble"}})
                    and base.exact(fit.get("effective_config"), identity.get("recipe"))
                    and base.exact(original.get("effective_config"), identity.get("recipe")),
                    "cached_recipe_semantics_changed")
                # Locate a real earlier uncached use of these exact physical
                # bytes. A hash synthesized only for the later recipe is not proof.
                first = []
                for prior in source.read("research_results.json", []):
                    if prior.get("trial_id") == result.get("trial_id"):
                        break
                    for side in ("candidate", "baseline"):
                        for previous_row in prior.get("evaluations", {}).get(side, []):
                            if previous_row.get("fit_trial_id") == row.get("fit_trial_id") and previous_row.get("cached_fit") is False:
                                first.append((prior, side, previous_row))
                _require(len(first) == 1, "cached_fit_original_use_missing_or_ambiguous")
                prior, side, first_row = first[0]
                _require(first_row.get("source_record_sha256") == row["source_record_sha256"]
                    and base.exact(first_row.get("execution_identity"), identity)
                    and first_row.get("execution_identity_sha256") == row["execution_identity_sha256"]
                    and first_row.get("status") == "ok" and base.exact(first_row.get("score"), fit.get("score"))
                    and first_row.get("split_hash") == fit.get("split_hash")
                    and (first_row.get("completion_evidence") or {}).get("complete") is True,
                    "cached_fit_original_use_changed")
                trials = base.prior._index(source.read("trials.json", []), "trial", source.errors)
                decisions = source.read("decision_state.json", {})
                action = prior.get("action", {})
                origin_id = action.get("trial_id") if side == "candidate" or prior.get("tool") == "ablate_feature_code" else action.get("baseline_trial_id")
                base._lineage(origin_id, trials, decisions)
                origin_recipe = copy.deepcopy(trials[origin_id]["candidate"])
                if side == "baseline" and prior.get("tool") == "ablate_feature_code":
                    for key in ("feature_code", "feature_code_sha256", "feature_request"):
                        origin_recipe.pop(key, None)
                _require(base.exact(actual, origin_recipe), "cached_original_recipe_source_changed")
                base._v32_cache_proofs.append({"research_id": result["trial_id"], "fit_trial_id": fit["trial_id"],
                    "original_research_id": prior["trial_id"], "original_recipe_trial_id": origin_id,
                    "source_record_sha256": row["source_record_sha256"], "execution_identity_sha256": row["execution_identity_sha256"],
                    "metadata_only_recipe_difference": not base.exact(actual, requested)})
                return {**fit, "candidate": copy.deepcopy(requested)}

        return strict_pair(result, candidate, anchor, hashes, metric, Source(), ablation=ablation)

    base._pair = pair


def provider_identity(events):
    """Separate wire integrity from a claim of actual MiMo participation.

    Offline contract fixtures intentionally traverse the real parser and save
    wire-shaped evidence. Matching hashes alone cannot label them live calls.
    The runner still owns credentials/preflight/endpoint and overall live audit.
    """
    responses = [row for row in events if row.get("event") == "response" and row.get("status") == "ok"]
    requested = sorted({str(row.get("model_requested")) for row in responses})
    returned = sorted({str(row.get("response_model")) for row in responses})
    matches = bool(responses) and requested == ["mimo-v2.6-flash"] and returned == ["mimo-v2.6-flash"]
    return {"exact_mimo_identity": matches, "successful_response_count": len(responses),
        "requested_models": requested, "response_models": returned,
        "scope": "saved model identities only; runner live transport/preflight checks are also required"}


def audit_family_transfers(path, *, archive_sha256=None, _modern=None, _base=None):
    """Verify research action → compilation → exact source → fresh primary fit."""
    if _modern is None or _base is None:
        _base, _modern, _ = _readers(archive_sha256)
    source = _modern.Evidence(path); errors = source.errors
    events = source.read("llm_events.jsonl", [])
    trials = _modern._index(source.read("trials.json", []), "trial", errors)
    results = source.read("research_results.json", [])
    accepted, compiled, trained, unavailable = [], [], [], []
    for event in events:
        action = event.get("action")
        if event.get("event") != "research_action_proposed" or not isinstance(action, dict) or action.get("tool") != "propose_family_transfer":
            continue
        try:
            _require(set(action) <= _ACTION_KEYS | {"evidence_audit"}, "unknown_transfer_action_field")
            parsed, proof, facts = _modern._wire(action.get("evidence_audit", {}), events)
            raw = parsed.get("research_actions", []) if isinstance(parsed, dict) else []
            _require(isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], dict)
                and set(raw[0]) <= _ACTION_KEYS and _modern.exact(_action_identity(action), raw[0]),
                "transfer_not_unique_provider_action")
            _require(action.get("evidence_claims") and _modern._claims(action, facts), "transfer_claims_unverified")
            accepted.append({"action": _action_identity(action), **proof})
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            errors.append({"reason": "family_transfer_action_provenance", "detail": str(exc)})
    for result in results:
        if result.get("tool") != "propose_family_transfer":
            continue
        try:
            _require(result.get("status") in {"compiled", "unavailable"}, "unknown_transfer_result_status")
            action = _action_identity(result.get("action", {})); audit = result.get("evidence_audit", {})
            proof = _modern._one(accepted, lambda row: _modern.exact(row["action"], action)
                and row.get("call") == audit.get("call") and row.get("request_sha256") == audit.get("request_sha256"))
            _require(result.get("initiator") == "llm" and result.get("new_training_performed") is False,
                     "transfer_compilation_not_training")
            parent = trials.get(action.get("source_trial_id"), {})
            _base._validity(parent)
            _require(parent.get("status") == "ok" and parent.get("purpose") == "primary_search"
                and all(parent.get(key) is True for key in ("worker_started", "training_started", "training_completed"))
                and _modern.finite(parent.get("score")) and isinstance(parent.get("candidate"), dict)
                and parent["candidate"].get("family") in _TRANSFER_SOURCE_FAMILIES
                and parent["candidate"].get("family") != action.get("family")
                and action.get("family") in {"catboost", "lightgbm", "xgboost"},
                "transfer_compilation_source_unverified")
            execution = parent.get("execution", {})
            _require(execution.get("status") == "ok" and type(execution.get("returncode")) is int
                and execution["returncode"] == 0, "transfer_compilation_source_execution_unverified")
            _require(result.get("score") is None and result.get("utility") is None,
                     "transfer_compilation_claims_quality")
            if result["status"] == "unavailable":
                _require(isinstance(result.get("error"), str) and bool(result["error"])
                    and "transfer_proposal" not in result
                    and not any(isinstance(row.get("candidate", {}).get("family_transfer"), dict)
                        and row["candidate"].get("evidence_audit", {}).get("call") == audit.get("call")
                        and row["candidate"].get("evidence_audit", {}).get("request_sha256") == audit.get("request_sha256")
                        for row in trials.values()), "unavailable_transfer_claims_execution")
                unavailable.append({"result_id": result.get("trial_id"), "error": result["error"], **proof})
                continue
            proposal = result.get("transfer_proposal", {})
            _require(proposal.get("source_trial_id") == action["source_trial_id"]
                and proposal.get("family") == action["family"]
                and proposal.get("requires_primary_and_secondary_validation") is True
                and proposal.get("publication_authorized") is False,
                "transfer_compilation_scope_unverified")
            compiled.append({"result_id": result.get("trial_id"), **proof})
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            errors.append({"reason": "family_transfer_compilation_provenance", "trial_id": result.get("trial_id"), "detail": str(exc)})
    for identifier, row in trials.items():
        candidate = row.get("candidate", {})
        if not isinstance(candidate.get("family_transfer"), dict) or row.get("origin", candidate.get("origin")) != "llm":
            continue
        try:
            trace = candidate["family_transfer"]; audit = candidate.get("evidence_audit", {})
            proof = _modern._one(compiled, lambda value: value.get("call") == audit.get("call")
                and value.get("request_sha256") == audit.get("request_sha256")
                and value["action"].get("source_trial_id") == candidate.get("parent_id")
                and value["action"].get("family") == candidate.get("family")
                and _modern.exact(value["action"].get("params"), candidate.get("params")))
            action = proof["action"]; parent = trials.get(action["source_trial_id"], {}); original = parent.get("candidate", {})
            _require(parent.get("status") == "ok" and parent.get("purpose") == "primary_search"
                and all(parent.get(key) is True for key in ("worker_started", "training_started", "training_completed"))
                and _modern.finite(parent.get("score")), "transfer_source_not_trained_primary")
            execution = parent.get("execution", {})
            _require(execution.get("status") == "ok" and type(execution.get("returncode")) is int
                and execution["returncode"] == 0, "transfer_source_execution_unverified")
            _base._validity(parent); _base._validity(row)
            _require(candidate.get("family") in {"catboost", "lightgbm", "xgboost"}
                and candidate.get("family") != original.get("family")
                and original.get("family") in _TRANSFER_SOURCE_FAMILIES
                and original.get("params", {}).get("residual_loss", "squared") == "squared"
                and candidate.get("params", {}).get("residual_loss", "squared") == "squared",
                "invalid_transfer_families")
            _require(row.get("purpose") == "primary_search", "transfer_not_primary_hypothesis")
            if row.get("status") == "ok":
                execution = row.get("execution", {})
                _require(all(row.get(key) is True for key in ("worker_started", "training_started", "training_completed"))
                    and _modern.finite(row.get("score")) and execution.get("status") == "ok"
                    and type(execution.get("returncode")) is int and execution["returncode"] == 0,
                    "transfer_successful_fit_unverified")
            _require(candidate.get("reference_ids") == [] and _modern.exact(candidate.get("evidence_claims"), action.get("evidence_claims")),
                     "transfer_changed_ancestry_or_claims")
            representation = {key: original[key] for key in _REPRESENTATION_KEYS if key in original}
            actual = {key: candidate[key] for key in _REPRESENTATION_KEYS if key in candidate}
            _require(_modern.exact(actual, representation), "transfer_changed_representation")
            source_recipe = {"family": original.get("family"), "params": original.get("params", {}), **representation}
            _require(trace.get("schema_version") == 1 and trace.get("tool") == "propose_family_transfer"
                and trace.get("source_trial_id") == parent.get("trial_id")
                and trace.get("source_family") == original.get("family")
                and trace.get("destination_family") == candidate.get("family"), "transfer_trace_identity")
            fingerprint = parent.get("semantic_fingerprint")
            _require(isinstance(fingerprint, str) and re.fullmatch(r"[a-f0-9]{16}", fingerprint),
                     "transfer_source_semantic_fingerprint_missing")
            _require(trace.get("source_recipe_sha256") == canonical_sha(source_recipe, ensure_ascii=True)
                and trace.get("representation_sha256") == canonical_sha(representation, ensure_ascii=True)
                and trace.get("source_split_hash") == parent.get("split_hash")
                and trace.get("source_semantic_fingerprint") == parent.get("semantic_fingerprint"), "transfer_source_hash_mismatch")
            _require(trace.get("training_counts_inherited") is False and trace.get("new_training_required") is True
                and trace.get("quality_promotion") is False and trace.get("publication_authorized") is False
                and "best_iteration" not in candidate.get("params", {}), "transfer_inherited_training_or_approval")
            if original.get("feature_code"):
                digest = hashlib.sha256(original["feature_code"].encode()).hexdigest()
                isolation = parent.get("feature_isolation", {})
                _require(parent.get("feature_applied") is True and parent.get("feature_code_sha256") == digest
                    and original.get("feature_code_sha256", digest) == digest
                    and isolation.get("filesystem_denied") is True and isolation.get("network_denied") is True
                    and isolation.get("input_contains_labels") is False, "transfer_generated_source_not_isolated")
            ancestry_errors = []
            ancestors = _modern._ancestry(identifier, trials, ancestry_errors)
            _require(not ancestry_errors, "transfer_missing_or_cyclic_ancestry")
            for ancestor in ancestors:
                _base._validity(trials[ancestor])
            trained.append({"trial_id": identifier, "source_trial_id": parent["trial_id"],
                "family": candidate["family"], "status": row.get("status"),
                "training_completed": row.get("training_completed") is True,
                "score": row.get("score"), "provider_proof": proof})
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            errors.append({"reason": "family_transfer_trial_provenance", "trial_id": identifier, "detail": str(exc)})
    return {"integrity": {"passed": not errors, "errors": errors}, "accepted_actions": accepted,
        "compiled": compiled, "unavailable": unavailable, "primary_trials": trained, "source_hashes": source.hashes,
        "scope": "saved family-transfer provenance; admission and final guards remain separate"}


def audit_run(path, *, archive_sha256=None):
    try:
        archive_sha256 = _bound_archive(archive_sha256)
        base, modern, legacy = _readers(archive_sha256)
        events_source = modern.Evidence(path)
        events = events_source.read("llm_events.jsonl", [])
        modern._strict_intent_matches = modern._intent_matches
        modern._intent_matches = lambda raw, accepted, trials: _normalization_match(raw, accepted, trials, events, modern)
        result = modern.audit_run(path)
        result["provider_identity"] = provider_identity(events)
        # Preserve the old reader's structural counts while avoiding its live
        # label for controlled/offline or unknown provider identities.
        result["raw_legacy_tool_counts"] = copy.deepcopy(result.get("counts", {}))
        if not result["provider_identity"]["exact_mimo_identity"]:
            result.get("counts", {})["direct_live_llm_tabm_trials"] = 0
        result["raw_before_v32_normalization_extension"] = base.audit_run(path)
        _install_cache_pair_reader(base)
        admission = base._admission(path, legacy)
        transfer = audit_family_transfers(path, archive_sha256=archive_sha256, _modern=modern, _base=base)
        result["whole_recipe_admission"] = admission
        result["verified_canonical_cache_uses"] = copy.deepcopy(base._v32_cache_proofs)
        result["family_transfer"] = transfer
        result["integrity"]["errors"].extend(events_source.errors + admission["integrity"]["errors"] + transfer["integrity"]["errors"])
        result["integrity"]["passed"] = not result["integrity"]["errors"]
        result["v32_extension"] = {"archive_sha256": archive_sha256,
            "pinned_v30_auditor_sha256": V30_AUDITOR_SHA256,
            "disabled_cleaning_requires_bound_normalization_receipt": True,
            "missing_repair_or_fact_provenance_waived": False,
            "auditor_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        return result
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, RecursionError) as exc:
        return {"scope": SCOPE, "integrity": {"passed": False,
            "errors": [{"reason": "v32_audit_schema_or_dependency_failure", "detail": str(exc)}]}}


def audit_ensembles(path, *, archive_sha256, raw_audit=None):
    base, _, _ = _readers(archive_sha256)
    unadapted = base.audit_ensembles(path, archive_sha256=archive_sha256, raw_audit=raw_audit)
    _install_cache_pair_reader(base)
    result = base.audit_ensembles(path, archive_sha256=archive_sha256, raw_audit=raw_audit)
    result["raw_before_v32_canonical_cache_extension"] = unadapted
    result["verified_canonical_cache_uses"] = copy.deepcopy(base._v32_cache_proofs)
    result["v32_extension"] = {"archive_sha256": archive_sha256,
        "pinned_v30_whole_recipe_policy_sha256": V30_AUDITOR_SHA256,
        "legacy_errors_removed": [], "auditor_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    return result


def _capacity_status_supplement(out, path, base, modern):
    """Replay the frozen research checks with proven derived statuses only."""
    source = modern.Evidence(path)
    trials = source.read("trials.json", [])
    indexed = modern._index(trials, "trial", source.errors)
    events = source.read("llm_events.jsonl", [])
    results = source.read("research_results.json", [])
    fits = [source.read(str(file.relative_to(Path(path))), {})
            for file in Path(path).glob("research_fits/*/evidence.json")]
    by_id = modern._index(fits, "fit", source.errors)
    changes, proofs, rejected = {}, [], []
    for result in results:
        for side, rows in result.get("evaluations", {}).items():
            for row in rows:
                if row.get("status") != "capacity_limited":
                    continue
                try:
                    fit = by_id.get(row.get("fit_trial_id"), {})
                    identity = row.get("execution_identity", {})
                    base._validity(fit); base._validity(row)
                    _require(fit.get("status") == "ok" and _capacity_limited(fit.get("metadata", {}))
                        and row.get("cached_fit") is False and (row.get("completion_evidence") or {}).get("complete") is False
                        and row.get("source_record_sha256") == canonical_sha(fit), "unproved_capacity_status")
                    _require(isinstance(identity, dict) and row.get("execution_identity_sha256") == canonical_sha(identity)
                        and base.exact(fit.get("effective_config"), identity.get("recipe"))
                        and fit.get("split_hash") == row.get("split_hash") == identity.get("split_hash")
                        and base.exact(fit.get("score"), row.get("score"))
                        and resource_contract.physical_resources_match(fit.get("execution_settings"), identity),
                        "capacity_execution_identity_changed")
                    execution = fit.get("execution", {})
                    _require(fit.get("purpose") == "secondary_validation" and fit.get("worker_started") is True
                        and fit.get("training_started") is True and fit.get("training_completed") is True
                        and execution.get("status") == "ok" and type(execution.get("returncode")) is int
                        and execution["returncode"] == 0, "capacity_physical_execution_unverified")
                    action = result.get("action", {})
                    source_id = action.get("trial_id") if side == "candidate" or result.get("tool") == "ablate_feature_code" else action.get("baseline_trial_id")
                    original = indexed.get(source_id, {})
                    expected = copy.deepcopy(original.get("candidate", {}))
                    if side == "baseline" and result.get("tool") == "ablate_feature_code":
                        for key in ("feature_code", "feature_code_sha256", "feature_request"):
                            expected.pop(key, None)
                    _require(bool(expected) and base.exact({key: value for key, value in fit.get("candidate", {}).items() if key in _RECIPE_KEYS | {"ensemble"}},
                        {key: value for key, value in expected.items() if key in _RECIPE_KEYS | {"ensemble"}}), "capacity_recipe_source_changed")
                    changes[fit["trial_id"]] = {**copy.deepcopy(fit), "status": "capacity_limited"}
                    proofs.append({"research_id": result["trial_id"], "fit_trial_id": fit["trial_id"],
                        "source_record_sha256": row["source_record_sha256"], "execution_identity_sha256": row["execution_identity_sha256"],
                        "physical_status": "ok", "derived_status": "capacity_limited", "admission_authorized": False})
                except (ValueError, TypeError, KeyError, AttributeError) as exc:
                    rejected.append({"research_id": result.get("trial_id"), "fit_trial_id": row.get("fit_trial_id"), "reason": str(exc)})
    # One invalid reference to the same physical fit must not borrow another
    # row's good proof when the old error identifies only result/fit IDs.
    invalid_fits = {row.get("fit_trial_id") for row in rejected}
    changes = {key: value for key, value in changes.items() if key not in invalid_fits}
    proofs = [proof for proof in proofs if proof["fit_trial_id"] not in invalid_fits]
    raw = copy.deepcopy(out["research_audit"])
    removed, replay = [], None
    if changes and not source.errors:
        reader = base._private(Path(__file__).resolve().parents[3] / ".local_setup/v21_audit_compat/research_adapter.py", RESEARCH_REPLAY_SHA256,
                               "_v32_capacity_research_replay")
        replay = reader.audit_research(trials, events, results,
            [changes.get(fit["trial_id"], fit) for fit in fits], "adaptive")
        pairs = {(proof["research_id"], proof["fit_trial_id"]) for proof in proofs}
        verified = set(replay.get("verified_result_ids", [])) & {proof["research_id"] for proof in proofs}
        remaining = []
        for error in raw["errors"]:
            exact_status = (set(error) == {"reason", "trial_id", "fit_trial_id"}
                and error.get("reason") == "secondary_fit_provenance_mismatch"
                and (error.get("trial_id"), error.get("fit_trial_id")) in pairs)
            dependent_fact = (set(error) == {"reason", "call", "fact_id"}
                and error.get("reason") == "research_fact_source_mismatch"
                and str(error.get("fact_id", "")).partition(":")[0] in verified)
            supported = (exact_status or dependent_fact) and error not in replay["errors"]
            (removed if supported else remaining).append(copy.deepcopy(error))
        if removed:
            out["research_audit"].update(errors=remaining, passed=not remaining)
            out.setdefault("checks", {})["research_evidence_integrity"] = not remaining
    out["v32_capacity_status_audit"] = {"raw_research_audit": raw, "private_replay": replay,
        "proofs": proofs, "rejected_projections": rejected, "removed_exact_errors": removed,
        "research_reader_sha256": RESEARCH_REPLAY_SHA256,
        "scope": "typed incomplete-fit status only; raw physical receipts retained; no eligibility or admission"}
    return out


def supplement_research_audit(frozen_audit, path, *, archive_sha256):
    """Remove only independently verified family-transfer schema-gap errors.

    The old reader expects action.trial_id, while this new tool deliberately
    uses source_trial_id. Its raw FAIL is retained. This grants no training,
    quality, repair, selected-ancestry or provider-transport qualification.
    """
    base, modern, _ = _readers(archive_sha256)
    proof = audit_family_transfers(path, archive_sha256=archive_sha256, _modern=modern, _base=base)
    out = copy.deepcopy(frozen_audit)
    research = out.get("research_audit")
    _require(isinstance(research, dict) and isinstance(research.get("errors"), list), "research_audit_missing")
    out["raw_before_v32_family_transfer_schema"] = copy.deepcopy(research)
    ids = {row["result_id"] for row in proof["compiled"] + proof["unavailable"]} if proof["integrity"]["passed"] else set()
    source = modern.Evidence(path)
    events = source.read("llm_events.jsonl", [])
    results = modern._index(source.read("research_results.json", []), "research", source.errors)
    removed, remaining = [], []
    for error in research["errors"]:
        supported = (isinstance(error, dict) and set(error) == {"reason", "trial_id"}
            and error.get("reason") in {"unknown_recipe_trial", "unsupported_research_tool"}
            and error.get("trial_id") in ids)
        if (not supported and isinstance(error, dict) and set(error) == {"reason", "call", "fact_id"}
                and error.get("reason") == "research_fact_source_mismatch"):
            try:
                result_id, field = error["fact_id"].split(":", 1)
                _require(result_id in ids and field in {"status", "score", "utility"}, "not_transfer_scalar_fact")
                call = error["call"]
                request = modern._one(events, lambda row: row.get("event") == "request" and row.get("call") == call)
                context = modern._one(events, lambda row: row.get("event") == "request_context" and row.get("call") == call)
                payload = context.get("payload"); _require(isinstance(payload, dict), "missing_visible_payload")
                digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
                _require(digest == request.get("payload_sha256") == context.get("payload_sha256")
                    and isinstance(request.get("request_sha256"), str)
                    and re.fullmatch(r"[a-f0-9]{64}", request["request_sha256"]), "visible_transfer_request_changed")
                summary = request.get("evidence_summary", {})
                _require(modern.exact(summary.get("observed_facts"), payload.get("observed_facts")), "visible_transfer_facts_changed")
                visible = modern._one(summary.get("research_result_evidence", []), lambda row: row.get("trial_id") == result_id)
                delivered = modern._one(payload.get("research_results", []), lambda row: row.get("trial_id") == result_id)
                fact = modern._one(summary.get("observed_facts", []), lambda row: row.get("fact_id") == error["fact_id"])
                saved = results[result_id]
                _require(all(field in row for row in (saved, visible, delivered))
                    and all(modern.exact(fact.get("value"), row[field]) for row in (saved, visible, delivered))
                    and visible.get("tool") == delivered.get("tool") == saved["tool"], "visible_transfer_scalar_changed")
                supported = True
            except (ValueError, TypeError, KeyError, AttributeError):
                pass
        (removed if supported and not source.errors else remaining).append(copy.deepcopy(error))
    research["errors"] = remaining
    if removed:
        research["passed"] = not remaining
        research["verified_result_ids"] = sorted(set(research.get("verified_result_ids", [])) | ids)
        out.setdefault("checks", {})["research_evidence_integrity"] = research["passed"]
    out["v32_family_transfer_schema_audit"] = {"archive_sha256": archive_sha256,
        "removed_exact_errors": removed, "source_proof": proof,
        "unverified_facts_or_repairs_waived": False,
        "scope": "new compiled-action schema only; legacy source/repair/fact/admission checks retained"}
    return _capacity_status_supplement(out, path, base, modern)
