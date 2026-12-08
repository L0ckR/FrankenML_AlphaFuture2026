"""Exact-release V41 temporal-column admission, citation-scope, empty-decision, child metadata and cleaning wire canonicalization observer; metadata only and no historical FAIL waiver.

The full V36 qualifier runs in a fresh, hash-pinned namespace. Selected-source,
split, ancestry and publication checks remain mandatory. The reviewed pre-fit
admission implementation is pinned separately; existing successful-fit guards
remain unchanged. An additional proof reconstructs the native fast-JSON request.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import re
from pathlib import Path
from types import SimpleNamespace
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_PATH = ROOT / "submissions/frankenml_solution_v41_rev19_temporal_column_admission_candidate_flat.zip"
PREDECESSOR = ROOT / "scripts/audit_v36_tools.py"
PREDECESSOR_SHA256 = "95a7314457d422bb393ed39a7b56bcd641a9220e556b2abdb3613b18f85a1f12"
ARCHIVE_SHA256 = {"v41": "f6464c798c79613a4cf71ba15f7cd14c156ff6742f3039e668f0eb86817e809b"}
ARCHITECTURES = {"v41": "sequential_v35"}
PARENT_CONTRACT_SOURCE_SHA256 = "b17debfa0f3f3f9fb66585ae7995d6b9d33d04e2338e05450a3ae9f47b805b92"
QUALIFIER_API_VERSION = 1
FULL_RUN_QUALIFIER = True
PREFLIGHT_SOURCE_SHA256 = {"frankenml_engine.py": "0a2059b80494d46f581ff7398f8d385c13a96443e8d10e787b49881ee78ae6f0",
    "frankenml_worker.py": "3e398448588de2ba9263c1deecf92dc1d1e4e8b0f7a5e856c7c3405eeaadd2f4",
    "frankenml_preflight.py": "ba94c7c181354aaffb21a17a41ee1ee9a57ae231b7a9eaad91f8d130936ad861"}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def strict_json_equal(left, right):
    dump = lambda value: json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return dump(left) == dump(right)


def canonical_planner_envelope(parsed):
    """Independent one-decision projection; no active payload salvage.

    A single inactive null is equivalent to no decisions only when the other
    known slot has exactly one nonempty object. Never infer an active decision
    or turn a partial-null response into a successful decision. The exact two-null
    shape alone represents an empty decision for current evidence, not a global
    stop, a selected model or a new experiment.
    """
    require(isinstance(parsed, dict) and parsed and
        set(parsed) <= {"candidates", "research_actions"}, "singleton_root_schema_invalid")
    null_keys = [key for key in parsed if parsed[key] is None]
    if set(parsed) == {"candidates", "research_actions"} and len(null_keys) == 2:
        return {key: [] for key in parsed}
    if null_keys:
        require(len(null_keys) == 1 and set(parsed) == {"candidates", "research_actions"},
            "inactive_null_needs_one_known_active_sibling")
        active = next(value for key, value in parsed.items() if key not in null_keys)
        active_items = [active] if isinstance(active, dict) else active
        require(isinstance(active_items, list) and len(active_items) == 1
            and isinstance(active_items[0], dict) and bool(active_items[0]),
            "inactive_null_needs_exactly_one_nonempty_object")
    result = copy.deepcopy(parsed)
    for key, value in parsed.items():
        if key in null_keys:
            result[key] = []
        elif isinstance(value, dict):
            require(bool(value), "singleton_empty_object_forbidden")
            result[key] = [copy.deepcopy(value)]
        else:
            require(isinstance(value, list), "singleton_container_type_invalid")
        require(len(result[key]) <= 1 and all(isinstance(item, dict) for item in result[key]),
            "singleton_multiple_or_malformed_decisions")
    require(not (result.get("candidates") and result.get("research_actions")),
        "singleton_simultaneous_decisions_forbidden")
    return result


def singleton_envelope_receipt(parsed):
    canonical = canonical_planner_envelope(parsed)
    digest = lambda value: hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if set(parsed) == {"candidates", "research_actions"} and all(value is None for value in parsed.values()):
        return {"schema_version": 3, "rule": "two_inactive_roots_to_empty_decision_v1",
            "raw_envelope_sha256": digest(parsed), "canonical_envelope_sha256": digest(canonical),
            "operations": [{"path": key, "rule": "explicit_null_no_action_to_empty_array_v1",
                "source_value_sha256": digest(None), "target_value_sha256": digest([])} for key in parsed]}
    nullable = any(value is None for value in parsed.values())
    operations = []
    for key, value in parsed.items():
        if value is None:
            operations.append({"path": key, "rule": "inactive_null_to_empty_array_v1",
                "source_value_sha256": digest(None), "target_value_sha256": digest([])})
        elif isinstance(value, dict):
            operations.append({"path": key, "rule": "object_to_singleton_array",
                "source_value_sha256": digest(value)})
    return {"schema_version": 2 if nullable else 1,
        "rule": "inactive_null_single_decision_v1" if nullable else "singleton_decision_container_v1",
        "raw_envelope_sha256": digest(parsed), "canonical_envelope_sha256": digest(canonical),
        "operations": operations}


def install_singleton_reader_projection(base, modern, legacy, proofs):
    """Install exact-archive projection only into fresh hash-pinned readers.

    Original files, Evidence readers, raw events and hashing functions are never
    changed. All planner decoder paths agree with production before projection;
    coder, repair and review roots pass through unchanged. Future private V29
    and V27 readers receive the same narrow adapter; historical raw views stay
    available through their untouched modules.
    """
    with consumer_module().archive_modules(ARCHIVE_PATH, ARCHIVE_SHA256["v41"]) as (_, planner):
        extract, validate, receipt, role_schema = planner._extract_json, planner.validate_planner_envelope, planner.planner_envelope_receipt, planner._response_schema
    def adapt(module, attribute):
        original = getattr(module, attribute)
        if getattr(original, "_singleton_projected", False): return
        def decode(text):
            parsed = original(text)
            if not (isinstance(parsed, dict) and set(parsed) & {"candidates", "research_actions"}):
                return parsed
            actual = extract(text)
            require(strict_json_equal(actual, parsed), "singleton_legacy_decoder_differs_from_exact_parser")
            projected = canonical_planner_envelope(actual)
            values, actions = validate(actual)
            expected = {key: values if key == "candidates" else actions for key in actual}
            require(strict_json_equal(projected, expected) and strict_json_equal(singleton_envelope_receipt(actual), receipt(actual)),
                "singleton_exact_source_projection_differs")
            proof = {**singleton_envelope_receipt(actual), "archive_sha256": ARCHIVE_SHA256["v41"],
                "response_text_sha256": hashlib.sha256(text.encode()).hexdigest(), "candidate_index": 0,
                "raw_provider_bytes_changed": False}
            if proof not in proofs: proofs.append(proof)
            return projected
        decode._singleton_projected = True
        setattr(module, attribute, decode)
        if attribute == "_decode":
            original_wire = module._wire
            def wire(audit, events):
                parsed, proof, facts = original_wire(audit, events)
                request = module._one(events, lambda event: event.get("event") == "request"
                    and event.get("call") == proof["call"] and event.get("request_sha256") == proof["request_sha256"])
                purpose = request.get("purpose")
                require(purpose == "planner" or not (isinstance(parsed, dict) and set(parsed) & {"candidates", "research_actions"}),
                    "singleton_planner_envelope_in_nonplanner_role")
                response = module._one(events, lambda event: event.get("event") == "response"
                    and event.get("call") == proof["call"] and event.get("request_sha256") == proof["request_sha256"]
                    and event.get("status") == "ok")
                actual = extract(response.get("response"))
                require(role_schema(purpose, actual), "singleton_successful_response_role_schema_invalid")
                if purpose == "planner":
                    response = module._one(events, lambda event: event.get("event") == "response"
                        and event.get("call") == proof["call"] and event.get("request_sha256") == proof["request_sha256"]
                        and event.get("status") == "ok")
                    actual = extract(response.get("response"))
                    require(strict_json_equal(parsed, canonical_planner_envelope(actual))
                        and strict_json_equal(response.get("planner_envelope"), singleton_envelope_receipt(actual)),
                        "singleton_response_receipt_missing_or_changed")
                    proof = {**proof, "planner_envelope": copy.deepcopy(response["planner_envelope"])}
                return parsed, proof, facts
            module._wire = wire
        else:
            original_proof = module._request_proof
            def request_proof(action, requests, contexts, responses):
                proof = original_proof(action, requests, contexts, responses)
                bound_requests = [r for r in requests if r.get("call") == proof["call"]
                    and r.get("request_sha256") == proof["request_sha256"]]
                require(len(bound_requests) == 1 and bound_requests[0].get("purpose") == "planner",
                    "singleton_action_nonplanner_request_forbidden")
                matches = [r for r in responses if r.get("call") == proof["call"]
                    and r.get("request_sha256") == proof["request_sha256"] and r.get("status") == "ok"]
                require(len(matches) == 1, "singleton_action_response_ambiguous")
                actual = extract(matches[0].get("response"))
                require(strict_json_equal(matches[0].get("planner_envelope"), singleton_envelope_receipt(actual)),
                    "singleton_action_response_receipt_missing_or_changed")
                return {**proof, "planner_envelope": copy.deepcopy(matches[0]["planner_envelope"])}
            module._request_proof = request_proof
    adapt(modern, "_decode"); adapt(legacy, "decoded_response")
    original_legacy, original_private = base._legacy, base._private
    def private(*args, **kwargs):
        module = original_private(*args, **kwargs)
        if Path(module.__file__).resolve() == ROOT / "scripts/audit_v29_tools.py": adapt(module, "_decode")
        return module
    def fresh_legacy():
        module = original_legacy(); adapt(module, "decoded_response"); return module
    base._private, base._legacy = private, fresh_legacy

def _base():
    require(file_sha(PREDECESSOR) == PREDECESSOR_SHA256, "v36_qualifier_source_changed")
    spec = importlib.util.spec_from_file_location("_v41_rev19_private_pinned_v36", PREDECESSOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ARCHIVE_SHA256 = dict(ARCHIVE_SHA256)
    module.ARCHITECTURES = dict(ARCHITECTURES)
    original = module.load_pinned

    def load_pinned(path, name):
        value = original(path, name)
        if Path(path).resolve() == ROOT / "scripts/audit_v36_atomic_ensemble.py":
            # Eight historical implementation pins remain unchanged. The
            # reviewed admission-only engine plus worker/preflight must match
            # this exact successor; no runtime source or failed receipt is waived.
            value.V36_ARCHIVE_SHA256 = ARCHIVE_SHA256["v41"]
            value.ALLOWED_ARCHIVES = {ARCHIVE_SHA256["v41"]}
            value.ATOMIC_SOURCE_SHA256 = {**value.ATOMIC_SOURCE_SHA256, **PREFLIGHT_SOURCE_SHA256}
        if Path(path).resolve() == ROOT / "versions/v36_component_quality/scripts/audit_v36_tool_reader.py":
            prior_readers = value._readers
            value._v41_rev19_envelope_proofs = []
            def readers(archive_sha256):
                base, modern, legacy = prior_readers(archive_sha256)
                install_singleton_reader_projection(base, modern, legacy, value._v41_rev19_envelope_proofs)
                return base, modern, legacy
            value._readers = readers
            prior_match = value._normalization_match
            value._v41_rev19_normalization_proofs = []
            def match(raw, accepted, trials, events, modern):
                # A claimed or required wire relocation cannot take the legacy
                # exact-match shortcut: its complete source-bound proof is mandatory.
                if cleaning_wire_proof_required(raw, accepted):
                    proof = cleaning_wire_normalization_proof(raw, accepted, trials, events, modern, value)
                else:
                    if prior_match(raw, accepted, trials, events, modern): return True
                    proof = fitted_order_normalization_proof(raw, accepted, trials, events, modern, value)
                if proof["passed"] and proof not in value._v41_rev19_normalization_proofs:
                    value._v41_rev19_normalization_proofs.append(proof)
                return proof["passed"]
            value._normalization_match = match
            prior_audit = value.audit_run
            def audit_run(*args, **kwargs):
                result = prior_audit(*args, **kwargs)
                result["v41_rev19_singleton_envelope_projection"] = {
                    "proofs": copy.deepcopy(value._v41_rev19_envelope_proofs),
                    "raw_provider_bytes_changed": False, "frozen_readers_changed": False,
                    "scope": "Private decoded container views only; exact raw request/response hashes remain authoritative"}
                result["v41_rev19_fitted_order_normalization"] = {"proofs": copy.deepcopy(value._v41_rev19_normalization_proofs),
                    "scope": "Exact raw child metadata placement and cleaning location projections before inheritance, plus source-bound fitted defaults, ordering, group merging and documented disabled-cleaning omission",
                    "raw_legacy_failures_preserved": True, "missing_provenance_waived": False}
                return result
            value.audit_run = audit_run
        return value
    module.load_pinned = load_pinned
    return module


_interface = _base()
DEPENDENCY_SHA256 = {**_interface.DEPENDENCY_SHA256, str(PREDECESSOR): PREDECESSOR_SHA256,
    str(ROOT / "scripts/audit_v41_tools.py"): "dadbdacc54726963e134ab632300696add9fdb4acf0d2da1882d7486c7a4f71b",
    str(ROOT / "scripts/audit_v37_tools.py"): "b004df8249f3598ce3279badeca04182623ce3db328d47327235986afe294c22",
    str(ROOT / "scripts/audit_v38_tools.py"): "81186b7428b4b2c0359cf20e38d2f7d03380c260d0abea720b682bb05e19f47c",
    str(ROOT / "scripts/audit_v39_tools.py"): "cbfdcca06bed5f4625aebfa8431ffedbc7eb5e432e83b09d29587b7f3d90b7fe"}
REQUIRED_CHECKS = (*_interface.REQUIRED_CHECKS, "native_json_wire_integrity", "prefit_rejection_integrity")


def verify_dependencies():
    require(all(file_sha(path) == digest for path, digest in DEPENDENCY_SHA256.items()),
        "qualification_dependency_inventory_changed")


def private_tools(archive_sha256):
    return _base().private_tools(archive_sha256)


def consumer_module():
    return _base().consumer_module()


def audit_tool_metadata(work, archive, archive_sha256):
    return _base().audit_tool_metadata(work, archive, archive_sha256)


def component_publication_audit(*args, **kwargs):
    return _base().component_publication_audit(*args, **kwargs)


def selected_ancestry_audit(*args, **kwargs):
    return _base().selected_ancestry_audit(*args, **kwargs)


FITTED_VALIDATOR_SOURCE_SHA256 = "0b12a799eba84aa83691e029edd25b63c2d02b8c0971b9d380b68bbd2d99eb3b"
CLEANING_VALIDATOR_SOURCE_SHA256 = "4a24361b266e058f26602b9196b57ba7cadc3ca11d40b32be6a05300ddaf76bc"


def cleaning_wire_proof_required(raw, accepted):
    """Never let an asserted wire transformation use an older fast path."""
    receipt = accepted.get("proposal_provenance") if isinstance(accepted, dict) else None
    if isinstance(receipt, dict) and ({"wire_canonicalization", "child_metadata_canonicalization"} & receipt.keys()):
        return True
    if not isinstance(raw, dict):
        return False
    container = raw.get("overrides") if "overrides" in raw else raw
    return (isinstance(container, dict) and
        (("overrides" in raw and bool({"hypothesis", "evidence_claims"} & container.keys()))
         or (isinstance(container.get("features"), dict) and "cleaning" in container["features"])))


def canonical_child_metadata_projection(raw):
    """Independent lossless placement of unique non-executable child metadata.

    Executable controls and values are untouched. Ambiguous explicit locations
    never choose a winner; unchanged production guards decide recipe validity.
    """
    require(isinstance(raw, dict), "child_metadata_proposal_not_object")
    json.dumps(raw, ensure_ascii=False, allow_nan=False)
    result = copy.deepcopy(raw)
    patch = result.get("overrides")
    fields = ("hypothesis", "evidence_claims")
    moved = [field for field in fields if isinstance(patch, dict) and field in patch]
    if not moved:
        return result, []
    require(isinstance(result.get("parent_id"), str) and bool(result["parent_id"].strip()),
        "child_metadata_requires_named_parent")
    operations = []
    for field in moved:
        require(field not in result, "child_metadata_duplicate_explicit_locations")
        value = patch[field]
        require(isinstance(value, str) if field == "hypothesis" else isinstance(value, list),
            "child_metadata_invalid_value_type")
        operations.append({"source_path": "overrides." + field, "destination_path": field,
            "source_value": copy.deepcopy(value)})
        result[field] = patch.pop(field)
    return result, operations


def canonical_cleaning_wire_projection(raw):
    """Independent location-only JSON projection, before parent inheritance.

    Literal null, empty objects, and delete markers remain literal. Their
    validity is decided by the unchanged inheritance and cleaning validators.
    No other field is promoted, removed, normalized, or interpreted here.
    """
    require(isinstance(raw, dict), "cleaning_wire_proposal_not_object")
    json.dumps(raw, ensure_ascii=False, allow_nan=False)
    result = copy.deepcopy(raw)
    child = "overrides" in result
    container = result.get("overrides") if child else result
    if not isinstance(container, dict):
        return result, []
    features = container.get("features")
    if not isinstance(features, dict) or "cleaning" not in features:
        return result, []
    require("cleaning" not in container, "cleaning_wire_duplicate_explicit_locations")
    supplied = copy.deepcopy(features["cleaning"])
    container["cleaning"] = features.pop("cleaning")
    prefix = "overrides." if child else ""
    operations = [{"source_path": prefix + "features.cleaning",
                   "destination_path": prefix + "cleaning", "source_value": supplied}]
    return result, operations


def cleaning_wire_resolved_projection(canonical, trials, modern, recipe_keys):
    """Independent existing inheritance and exact source-reference semantics.

    This resolves the planner stage only: it never manufactures replacement
    source, certifies a coder call or waives later source and repair proofs.
    """
    parent = {}
    if "overrides" in canonical:
        record = trials.get(canonical.get("parent_id"), {})
        parent = record.get("candidate")
        require(record.get("status") == "ok" and isinstance(parent, dict), "cleaning_wire_parent_missing")
        patch = canonical["overrides"]
        require(isinstance(patch, dict), "cleaning_wire_overrides_not_object")
        result = modern._merge({k:v for k,v in parent.items() if k in recipe_keys}, patch)
        delete = lambda x: modern.exact(x, {"$delete": True})
        if any(delete(patch.get(k)) for k in ("feature_code", "feature_code_sha256")):
            for k in ("feature_code", "feature_code_sha256", "feature_request"):
                result.pop(k, None)
            if isinstance(result.get("features"), dict): result["features"].pop("feature_request", None)
    else:
        require(canonical.get("parent_id") is None, "cleaning_wire_child_requires_overrides")
        result = {k:copy.deepcopy(v) for k,v in canonical.items() if k in recipe_keys}
    features = result.get("features")
    nested = features.pop("feature_request", None) if isinstance(features, dict) else None
    requests = []
    for value in (result.get("feature_request"), nested):
        require(value is None or isinstance(value, str), "cleaning_wire_feature_request_type")
        requests.append(value.strip() or None if isinstance(value, str) else None)
    top, nested = requests
    require(not (top and nested and top != nested), "cleaning_wire_conflicting_feature_requests")
    if top or nested: result["feature_request"] = top or nested
    else: result.pop("feature_request", None)
    prior_code, reference = parent.get("feature_code"), result.get("feature_code_sha256")
    new_request = bool(result.get("feature_request")) and result["feature_request"] != parent.get("feature_request")
    if reference is not None:
        require(isinstance(reference, str) and isinstance(prior_code, str)
            and hashlib.sha256(prior_code.encode()).hexdigest() == reference,
            "cleaning_wire_parent_code_reference_mismatch")
        require(not result.get("feature_code") or result["feature_code"] == prior_code,
            "cleaning_wire_inline_code_reference_conflict")
        result.pop("feature_code_sha256")
        if new_request: result.pop("feature_code", None)
        else: result["feature_code"] = prior_code
    elif new_request and prior_code and result.get("feature_code") == prior_code:
        result.pop("feature_code", None)
    return result


def cleaning_wire_planner_stage(accepted, events, modern, tools):
    """Separate an exact planner receipt from a later, separately bound coder.

    No arbitrary code change is ignored: a new source string needs the original
    accepted proposal, delivered coder candidate, successful wire response and
    final feature_code event. Full qualification still verifies its execution.
    """
    receipt = accepted.get("proposal_provenance", {})
    recipe = lambda value: {k:v for k,v in value.items() if k in tools._RECIPE_KEYS}
    if tools.canonical_sha(recipe(accepted)) == receipt.get("normalized_recipe_sha256"):
        return accepted, None
    proposals = [candidate for event in events if event.get("event") == "proposals"
        for candidate in event.get("accepted", []) if isinstance(candidate, dict)
        and modern.exact(candidate.get("proposal_provenance"), receipt)]
    require(len(proposals) == 1, "cleaning_wire_original_planner_candidate_unbound")
    initial = proposals[0]
    require(tools.canonical_sha(recipe(initial)) == receipt.get("normalized_recipe_sha256"),
        "cleaning_wire_initial_normalized_hash_mismatch")
    require(initial.get("feature_request") and not initial.get("feature_code")
        and isinstance(accepted.get("feature_code"), str) and accepted["feature_code"],
        "cleaning_wire_unproved_postplanner_recipe_change")
    require(modern.exact({k:v for k,v in recipe(initial).items() if k != "feature_code"},
        {k:v for k,v in recipe(accepted).items() if k != "feature_code"}),
        "cleaning_wire_coder_changed_other_recipe_values")
    for key in ("parent_id", "reference_ids", "evidence_claims", "evidence_audit"):
        require(modern.exact(initial.get(key), accepted.get(key)), "cleaning_wire_coder_changed_ancestry_or_claims")
    code_events = [event for event in events if event.get("event") == "feature_code"
        and isinstance(event.get("candidate"), dict)
        and modern.exact(event["candidate"].get("proposal_provenance"), receipt)
        and modern.exact(recipe(event["candidate"]), recipe(accepted))]
    require(len(code_events) == 1, "cleaning_wire_coder_acceptance_event_unbound")
    proofs = []
    for request in events:
        if request.get("event") != "request" or request.get("purpose") not in {"feature_coder", "feature_code_repair"}:
            continue
        contexts = [event for event in events if event.get("event") == "request_context"
            and event.get("call") == request.get("call") and event.get("payload_sha256") == request.get("payload_sha256")]
        if len(contexts) != 1: continue
        payload = contexts[0].get("payload", {})
        candidate = payload.get("candidate")
        if not isinstance(candidate, dict) or not modern.exact(recipe(candidate), recipe(initial)):
            continue
        if not modern.exact(candidate.get("proposal_provenance"), receipt): continue
        facts = payload.get("observed_facts", [])
        parsed, wire, _ = modern._wire({"call":request.get("call"),
            "request_sha256":request.get("request_sha256"), "observed_facts_sha256":tools.canonical_sha(facts)}, events)
        if (type(request.get("call")) is int and request["call"] > receipt["call"] and isinstance(parsed, dict)
                and parsed.get("feature_code") == accepted["feature_code"]):
            proofs.append({**wire,"purpose":request["purpose"],
                "feature_code_sha256":hashlib.sha256(accepted["feature_code"].encode()).hexdigest()})
    require(len(proofs) == 1, "cleaning_wire_generated_source_wire_unbound")
    return initial, proofs[0]


def cleaning_wire_normalization_proof(raw, accepted, trials, events, modern, tools):
    """Bind raw syntax, the exact location projection, inheritance and output.

    This proof is not a generic repair exception. Exact archived validators
    still reject unknown/invalid controls; every unrelated recipe value and
    every existing request, citation, source and ancestry binding is retained.
    """
    try:
        require(isinstance(raw, dict) and isinstance(accepted, dict), "cleaning_wire_invalid_proposal")
        metadata_canonical, metadata_operations = canonical_child_metadata_projection(raw)
        receipt, evidence = accepted.get("proposal_provenance"), accepted.get("evidence_audit")
        require(isinstance(receipt, dict) and isinstance(evidence, dict), "cleaning_wire_missing_provenance")
        require(type(receipt.get("schema_version")) is int and receipt["schema_version"] == 1
            and receipt.get("stage") == "planner_acceptance_before_queue", "cleaning_wire_receipt_scope")
        require(receipt.get("call") == evidence.get("call")
            and receipt.get("request_sha256") == evidence.get("request_sha256"), "cleaning_wire_request_changed")
        require(receipt.get("raw_parent_id") == raw.get("parent_id") == accepted.get("parent_id"),
            "cleaning_wire_ancestry_changed")
        require(modern.exact(metadata_canonical.get("evidence_claims", []), accepted.get("evidence_claims", [])),
            "cleaning_wire_claims_changed")
        parsed, wire, facts = modern._wire(evidence, events)
        values, index = parsed.get("candidates"), receipt.get("proposal_index")
        require(type(index) is int and isinstance(values, list) and 0 <= index < len(values)
            and modern.exact(values[index], raw) and modern._claims(accepted, facts),
            "cleaning_wire_raw_intent_or_claims_unbound")
        mirrors = [event for event in events if event.get("event") == "proposal_normalized"
            and modern.exact(event.get("provenance"), receipt)]
        require(len(mirrors) == 1, "cleaning_wire_normalization_event_unbound")
        canonical, operations = canonical_cleaning_wire_projection(metadata_canonical)
        require(bool(metadata_operations or operations), "cleaning_wire_no_actual_relocation")
        if metadata_operations:
            expected_metadata = {"schema_version": 1, "rule": "child_metadata_to_siblings_v1",
                "raw_proposal_sha256": tools.canonical_sha(raw),
                "canonical_proposal_sha256": tools.canonical_sha(metadata_canonical),
                "operations": metadata_operations}
            require(modern.exact(receipt.get("child_metadata_canonicalization"), expected_metadata),
                "child_metadata_receipt_projection_differs")
        else:
            require("child_metadata_canonicalization" not in receipt, "child_metadata_spurious_receipt")
        if operations:
            require(len(operations) == 1, "cleaning_wire_projection_operation_count")
            expected_wire = {"schema_version": 1, "rule": "nested_cleaning_to_recipe_v1",
                "canonical_proposal_sha256": tools.canonical_sha(canonical), "operations": operations}
            require(modern.exact(receipt.get("wire_canonicalization"), expected_wire),
                "cleaning_wire_receipt_projection_differs")
        else:
            require("wire_canonicalization" not in receipt, "cleaning_wire_spurious_receipt")
        resolved = cleaning_wire_resolved_projection(canonical, trials, modern, tools._RECIPE_KEYS)
        planner_accepted, coder_proof = cleaning_wire_planner_stage(accepted, events, modern, tools)
        normalized = {key: value for key, value in planner_accepted.items() if key in tools._RECIPE_KEYS}
        require(receipt.get("raw_proposal_sha256") == tools.canonical_sha(raw)
            and receipt.get("resolved_recipe_sha256") == tools.canonical_sha(resolved)
            and receipt.get("normalized_recipe_sha256") == tools.canonical_sha(normalized),
            "cleaning_wire_provenance_digest_changed")
        with zipfile.ZipFile(ARCHIVE_PATH) as archive:
            require(hashlib.sha256(archive.read("frankenml_cleaning.py")).hexdigest()
                == CLEANING_VALIDATOR_SOURCE_SHA256, "cleaning_wire_validator_source_changed")
            require(hashlib.sha256(archive.read("frankenml_fitted_transforms.py")).hexdigest()
                == FITTED_VALIDATOR_SOURCE_SHA256, "cleaning_wire_fitted_validator_source_changed")
        with consumer_module().archive_modules(ARCHIVE_PATH, ARCHIVE_SHA256["v41"]) as (_, planner):
            from frankenml_cleaning import normalize_cleaning_config
            from frankenml_context import resolve_recipe_override
            from frankenml_fitted_transforms import _validate_config
            planner_response = modern._one(events, lambda event: event.get("event") == "response"
                and event.get("call") == receipt["call"] and event.get("request_sha256") == receipt["request_sha256"]
                and event.get("status") == "ok")
            require(modern.exact(canonical_planner_envelope(planner._extract_json(planner_response["response"])), parsed),
                "cleaning_wire_raw_production_parser_rejected")
            exact_metadata, exact_metadata_operations = planner.normalize_child_metadata_wire_proposal(copy.deepcopy(raw))
            require(modern.exact(exact_metadata, metadata_canonical)
                and modern.exact(exact_metadata_operations, metadata_operations),
                "child_metadata_exact_zip_projection_differs")
            exact_canonical, exact_operations = planner.normalize_cleaning_wire_proposal(exact_metadata)
            require(modern.exact(exact_canonical, canonical) and modern.exact(exact_operations, operations),
                "cleaning_wire_exact_zip_projection_differs")
            actual_resolved = resolve_recipe_override(exact_canonical, list(trials.values()))
            actual_resolved = planner._normalize_feature_request(actual_resolved)
            actual_resolved = planner._materialize_parent_code(actual_resolved,
                {key:row.get("candidate", {}) for key,row in trials.items()})
            require(modern.exact({key: value for key, value in actual_resolved.items()
                if key in tools._RECIPE_KEYS}, resolved), "cleaning_wire_exact_inheritance_differs")
            require(actual_resolved.get("parent_id") == accepted.get("parent_id")
                and actual_resolved.get("reference_ids", []) == accepted.get("reference_ids", []),
                "cleaning_wire_resolved_ancestry_changed")
            projected = copy.deepcopy(resolved)
            documented = []
            if "cleaning" in resolved:
                clean = normalize_cleaning_config(resolved["cleaning"])
                if clean["method"] == "none":
                    projected.pop("cleaning")
                    documented = [{"path": "cleaning", "rule": "cleaning_disabled_omitted",
                        "source_value": copy.deepcopy(resolved["cleaning"]), "destination": "absent"}]
                else:
                    projected["cleaning"] = clean
            features = projected.get("features")
            if isinstance(features, dict) and "fitted_transforms" in features:
                original = features["fitted_transforms"]
                fitted = canonical_fitted_projection(original)
                require(modern.exact(_validate_config(original), fitted),
                    "cleaning_wire_exact_fitted_projection_differs")
                if fitted["numeric"] or fitted["groups"]:
                    features["fitted_transforms"] = fitted
                else:
                    features.pop("fitted_transforms")
            require(modern.exact(receipt.get("documented_normalizations"), documented),
                "cleaning_wire_other_normalization_unbound")
            require(modern.exact(projected, normalized), "cleaning_wire_other_recipe_change")
            sanitized = planner.sanitize_candidate(actual_resolved)
            if metadata_operations:
                require(isinstance(sanitized, dict) and modern.exact(
                    sanitized.get("hypothesis"), planner_accepted.get("hypothesis")),
                    "child_metadata_hypothesis_changed")
            require(isinstance(sanitized, dict) and modern.exact(
                {key: value for key, value in sanitized.items() if key in tools._RECIPE_KEYS}, normalized),
                "cleaning_wire_exact_zip_sanitizer_differs")
            if coder_proof is not None:
                code_response = next(event for event in events if event.get("event") == "response"
                    and event.get("call") == coder_proof["call"] and event.get("status") == "ok")
                parsed_code = planner._extract_json(code_response["response"])
                require(planner._response_schema(coder_proof["purpose"], parsed_code)
                    and parsed_code.get("feature_code") == accepted["feature_code"]
                    and planner.validate_feature_code(accepted["feature_code"])[0], "cleaning_wire_invalid_generated_source")
        return {"passed": True, **wire, "proposal_index": index,
            "subsequent_coder_proof": coder_proof,
            "rule": "source_bound_child_metadata_wire_relocation_v1" if metadata_operations else "source_bound_cleaning_wire_relocation_v1",
            "archive_sha256": ARCHIVE_SHA256["v41"],
            "raw_proposal_sha256": receipt["raw_proposal_sha256"],
            "canonical_proposal_sha256": tools.canonical_sha(canonical),
            **({"child_metadata_operations": metadata_operations,
                "child_metadata_canonical_proposal_sha256": tools.canonical_sha(metadata_canonical)} if metadata_operations else {}),
            "resolved_recipe_sha256": receipt["resolved_recipe_sha256"],
            "normalized_recipe_sha256": receipt["normalized_recipe_sha256"],
            "operations": operations, "cleaning_validator_source_sha256": CLEANING_VALIDATOR_SOURCE_SHA256}
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError) as exc:
        return {"passed": False, "reason": str(exc)}


def canonical_fitted_projection(config):
    """Independent JSON-domain projection of the pinned fitted validator.

    Explicit values are retained except its declared int/float representation
    coercions. Only omitted defaults, deterministic ordering and equivalent
    group merging may change representation; invalid declarations fail closed.
    """
    statistics = ("mean", "std", "count", "deviation")
    if config is None:
        config = {}
    require(isinstance(config, dict) and set(config) <= {"numeric", "groups"}, "fitted_unknown_config_fields")
    numeric, groups = config.get("numeric", []), config.get("groups", [])
    require(isinstance(numeric, list) and len(numeric) <= 8, "fitted_numeric_shape_or_limit")
    require(isinstance(groups, list) and len(groups) <= 4, "fitted_group_shape_or_limit")
    clean_numeric, clean_groups, identities = [], [], set()

    def strings(value, maximum):
        require(isinstance(value, list) and 1 <= len(value) <= maximum
            and all(isinstance(v, str) and v for v in value)
            and len(set(value)) == len(value), "fitted_distinct_string_list_required")
        return list(value)

    def probability(value):
        require(type(value) in (int, float), "fitted_probability_type")
        number = float(value)
        require(math.isfinite(number) and 0 <= number <= 1, "fitted_probability_range")
        return number

    for spec in numeric:
        require(isinstance(spec, dict), "fitted_numeric_spec_shape")
        kind, column = spec.get("kind"), spec.get("column")
        require(kind in ("winsorize", "quantile_normal", "quantile_uniform")
            and isinstance(column, str) and column, "fitted_numeric_kind_or_column")
        allowed = {"kind", "column", "lower", "upper"} if kind == "winsorize" else {"kind", "column", "n_quantiles"}
        require(set(spec) <= allowed, "fitted_unknown_numeric_fields")
        identity = (column, kind)
        require(identity not in identities, "fitted_duplicate_numeric_transform")
        identities.add(identity)
        item = {"column": column, "kind": kind}
        if kind == "winsorize":
            lower, upper = probability(spec.get("lower", .01)), probability(spec.get("upper", .99))
            require(lower < upper, "fitted_winsor_bounds_order")
            item.update(lower=lower, upper=upper)
        else:
            count = spec.get("n_quantiles", 128)
            require(type(count) is int and 2 <= count <= 256, "fitted_quantile_count")
            item["n_quantiles"] = count
        clean_numeric.append(item)
    for spec in groups:
        require(isinstance(spec, dict) and set(spec) <= {"by", "columns", "statistics"}, "fitted_unknown_group_fields")
        by = sorted(strings(spec.get("by"), 2))
        columns = strings(spec.get("columns"), 8)
        supplied = strings(spec.get("statistics", list(statistics)), 4)
        require(set(supplied) <= set(statistics) and not (set(by) & set(columns)), "fitted_group_stat_or_key_conflict")
        selected = [name for name in statistics if name in supplied]
        for column in columns:
            for stat in selected:
                identity = (tuple(by), column, stat)
                require(identity not in identities, "fitted_duplicate_group_output")
                identities.add(identity)
        clean_groups.append({"by": by, "columns": columns, "statistics": selected})
    require(len(clean_numeric) + sum(len(g["columns"])*len(g["statistics"]) for g in clean_groups) <= 24,
        "fitted_output_capacity_exceeded")
    merged = {}
    for spec in clean_groups:
        key = (tuple(spec["by"]), tuple(spec["statistics"]))
        merged.setdefault(key, []).extend(spec["columns"])
    canonical_groups = [{"by": list(by), "columns": sorted(columns), "statistics": list(stats)}
        for (by, stats), columns in sorted(merged.items())]
    clean_numeric.sort(key=lambda spec: (spec["column"], spec["kind"]))
    return {"numeric": clean_numeric, "groups": canonical_groups}


def fitted_order_normalization_proof(raw, accepted, trials, events, modern, tools):
    """Verify every fitted canonicalization against independent and exact-ZIP projections.

    Nothing outside fitted declarations changes except the already documented
    disabled-cleaning omission. Raw wire, ancestry, citations, all recipe hashes
    and the unique normalization receipt remain mandatory.
    """
    try:
        require(isinstance(raw, dict) and isinstance(accepted, dict), "invalid_transform_proposal")
        receipt, evidence = accepted.get("proposal_provenance"), accepted.get("evidence_audit")
        require(isinstance(receipt, dict) and isinstance(evidence, dict), "missing_transform_provenance")
        require(receipt.get("schema_version") == 1 and receipt.get("stage") == "planner_acceptance_before_queue",
            "unexpected_transform_receipt_scope")
        require(receipt.get("call") == evidence.get("call")
            and receipt.get("request_sha256") == evidence.get("request_sha256"), "transform_request_changed")
        require(receipt.get("raw_parent_id") == raw.get("parent_id") == accepted.get("parent_id"), "transform_ancestry_changed")
        require(modern.exact(raw.get("evidence_claims", []), accepted.get("evidence_claims", [])), "transform_claims_changed")
        parsed, wire, facts = modern._wire(evidence, events)
        values, index = parsed.get("candidates"), receipt.get("proposal_index")
        require(type(index) is int and isinstance(values, list) and 0 <= index < len(values)
            and modern.exact(values[index], raw) and modern._claims(accepted, facts), "transform_raw_intent_or_claims_unbound")
        mirrors = [e for e in events if e.get("event") == "proposal_normalized" and modern.exact(e.get("provenance"), receipt)]
        require(len(mirrors) == 1, "transform_normalization_event_unbound")
        resolved = tools._resolved_recipe(raw, trials, modern)
        normalized = {k:v for k,v in accepted.items() if k in tools._RECIPE_KEYS}
        require(not any(k in resolved for k in ("feature_code", "feature_code_sha256", "feature_request")),
            "transform_scope_excludes_generated_code")
        require(receipt.get("raw_proposal_sha256") == tools.canonical_sha(raw)
            and receipt.get("resolved_recipe_sha256") == tools.canonical_sha(resolved)
            and receipt.get("normalized_recipe_sha256") == tools.canonical_sha(normalized), "transform_provenance_digest_changed")
        require(isinstance(resolved.get("features"), dict) and "fitted_transforms" in resolved["features"],
            "transform_projection_missing")
        original = resolved["features"]["fitted_transforms"]
        expected = canonical_fitted_projection(original)
        projected = copy.deepcopy(resolved)
        if expected["numeric"] or expected["groups"]:
            projected["features"]["fitted_transforms"] = expected
        else:
            projected["features"].pop("fitted_transforms")
        documented = []
        if "cleaning" in resolved and "cleaning" not in normalized:
            disabled = resolved["cleaning"]
            require(disabled is None or modern.exact(disabled, {}) or modern.exact(disabled, {"method":"none"}),
                "active_cleaning_cannot_disappear")
            documented = [{"path":"cleaning", "rule":"cleaning_disabled_omitted", "source_value":disabled,
                "destination":"absent"}]
            projected.pop("cleaning")
        require(modern.exact(receipt.get("documented_normalizations"), documented), "unbound_other_normalization")
        require(not modern.exact(resolved, normalized) and modern.exact(projected, normalized),
            "transform_change_outside_pinned_canonicalization")
        with zipfile.ZipFile(ARCHIVE_PATH) as archive:
            require(hashlib.sha256(archive.read("frankenml_fitted_transforms.py")).hexdigest() == FITTED_VALIDATOR_SOURCE_SHA256,
                "fitted_validator_source_changed")
        with consumer_module().archive_modules(ARCHIVE_PATH, ARCHIVE_SHA256["v41"]) as (_, planner):
            from frankenml_fitted_transforms import _validate_config
            from frankenml_context import resolve_recipe_override
            require(modern.exact(_validate_config(original), expected), "transform_exact_zip_validation_differs")
            actual_resolved = resolve_recipe_override(copy.deepcopy(raw), list(trials.values()))
            require(actual_resolved.get("parent_id") == accepted.get("parent_id")
                and actual_resolved.get("reference_ids", []) == accepted.get("reference_ids", []), "transform_resolved_ancestry_changed")
            sanitized = planner.sanitize_candidate(actual_resolved)
            require(isinstance(sanitized, dict) and modern.exact(
                {k:v for k,v in sanitized.items() if k in tools._RECIPE_KEYS}, normalized), "transform_exact_zip_sanitizer_differs")
        return {"passed": True, **wire, "proposal_index": index,
            "rule": "source_bound_full_fitted_transform_canonicalization",
            "archive_sha256": ARCHIVE_SHA256["v41"], "validator_source_sha256": FITTED_VALIDATOR_SOURCE_SHA256,
            "raw_proposal_sha256": receipt["raw_proposal_sha256"],
            "resolved_recipe_sha256": receipt["resolved_recipe_sha256"], "normalized_recipe_sha256": receipt["normalized_recipe_sha256"]}
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError) as exc:
        return {"passed": False, "reason": str(exc)}


FEATURE_CONTRACT_SOURCE_SHA256 = {
    'frankenml_fitted_transforms.py': '0b12a799eba84aa83691e029edd25b63c2d02b8c0971b9d380b68bbd2d99eb3b',
    'frankenml_candidates.py': '4700c77a0698d9707544a35cb2ce744b20d577ba0a1a9779a295bcd601a3634c',
    'frankenml_features.py': '815736775a7f0de885d8801e3b3117bc4485a280798c280d3bfa9ab3a5df75e9',
}


def typed_feature_response_contract_audit(payload, planner):
    """Independently check typed prompt data against unchanged production validators.

    Equality to the exact planner producer is necessary but insufficient: enums,
    defaults, bounds and final-fact citation obligations are derived below from
    the execution validators. This proves delivered guidance, not model obedience
    or provider-enforced JSON Schema. No model fit or network request is made.
    """
    import frankenml_fitted_transforms as transforms
    from frankenml_candidates import normalize_fitted_feature_config
    from frankenml_research import validate_evidence_claims
    constraints = payload.get('response_constraints', {})
    feature = constraints.get('feature_controls')
    # The full qualifier already requires toolkit_enabled=True. Reconstruct
    # that exact request policy without relying on the auditor's environment.
    expected_feature = copy.deepcopy(planner._feature_control_contract())
    expected_feature['fitted_transforms']['enabled'] = True
    require(isinstance(feature, dict)
        and strict_json_equal(feature, expected_feature),
        'typed_feature_projection_missing_or_changed')
    require(feature.get('schema') == 'production_feature_controls_v1'
        and feature.get('role') == 'X-column controls; task.target is label-only, never a fitted group input.'
        and feature.get('validator_source_sha256') == FEATURE_CONTRACT_SOURCE_SHA256,
        'typed_feature_validator_binding_or_role_changed')
    with zipfile.ZipFile(ARCHIVE_PATH) as archive:
        require(all(hashlib.sha256(archive.read(name)).hexdigest() == digest
                    for name, digest in FEATURE_CONTRACT_SOURCE_SHA256.items()),
            'typed_feature_validator_archive_source_changed')
    fitted = feature.get('fitted_transforms', {})
    numeric = fitted.get('numeric', {})
    items = numeric.get('items', {})
    require(set(transforms._KINDS) == {'quantile_normal', 'quantile_uniform', 'winsorize'}
        and items.get('kind_enum') == list(transforms._KINDS),
        'typed_feature_numeric_kind_registry_changed')
    require(fitted.get('type') == ['object', 'null'] and fitted.get('allowed_keys') == ['numeric', 'groups']
        and fitted.get('empty_or_null_means') == 'off'
        and numeric.get('type') == 'array' and type(numeric.get('maxItems')) is int
        and numeric['maxItems'] == transforms.MAX_NUMERIC_SPECS
        and numeric.get('unique_by') == ['column', 'kind']
        and items.get('type') == 'object'
        and strict_json_equal(items.get('column'), {'type': 'string', 'minLength': 1, 'must_exist': True,
            'training_dtype': 'real numeric; not bool or numeric-looking text'}),
        'typed_feature_numeric_shape_or_bound_changed')
    definitions = items.get('by_kind', {})
    require(set(definitions) == set(transforms._KINDS), 'typed_feature_kind_definition_coverage_changed')
    for kind in transforms._KINDS:
        default = transforms.FittedTransforms({'numeric': [{'column': '__audit_column__', 'kind': kind}]}).config['numeric'][0]
        if kind == 'winsorize':
            fields = {key: {'type': 'number', 'finite': True, 'boolean_allowed': False,
                'minimum': 0, 'maximum': 1, 'default': default[key]} for key in ('lower', 'upper')}
            relation = 'lower < upper'
        else:
            fields = {'n_quantiles': {'type': 'integer', 'boolean_allowed': False,
                'minimum': 2, 'maximum': 256, 'default': default['n_quantiles']}}
            relation = None
        expected = {'required': ['column', 'kind'], 'allowed_keys': ['column', 'kind', *fields],
                    'optional_fields': fields, 'constraint': relation}
        require(strict_json_equal(definitions[kind], expected), 'typed_feature_kind_field_contract_changed')
    groups = fitted.get('groups', {})
    require(strict_json_equal(groups, {'type': 'array', 'maxItems': transforms.MAX_GROUP_SPECS,
        'items': {'type': 'object', 'allowed_keys': ['by', 'columns', 'statistics'],
            'required': ['by', 'columns'],
            'by': {'type': 'array[string]', 'minItems': 1, 'maxItems': 2, 'uniqueItems': True},
            'columns': {'type': 'array[string]', 'minItems': 1, 'maxItems': 8, 'uniqueItems': True},
            'statistics': {'type': 'array[string]', 'minItems': 1, 'maxItems': len(transforms._STATISTICS),
                'uniqueItems': True, 'enum': list(transforms._STATISTICS), 'default': list(transforms._STATISTICS)},
            'constraint': 'by and columns disjoint; no duplicate group outputs'}}),
        'typed_feature_group_contract_changed')
    for key, expected in [('max_output_columns', transforms.MAX_OUTPUT_COLUMNS),
                          ('max_learned_keys_per_group', transforms.MAX_GROUP_KEYS),
                          ('max_quantile_fit_rows', transforms.MAX_QUANTILE_ROWS)]:
        require(type(fitted.get(key)) is int and fitted[key] == expected, 'typed_feature_capacity_changed')
    supported = []
    for family in sorted(planner.FAMILIES):
        try:
            normalize_fitted_feature_config({'fitted_transforms': {'numeric': [
                {'column': '__audit_column__', 'kind': transforms._KINDS[0]}]}}, family)
        except (ValueError, TypeError):
            continue
        supported.append(family)
    require(fitted.get('supported_families') == supported, 'typed_feature_family_support_changed')
    require(fitted.get('locations') == {'child': 'candidates[i].overrides.features.fitted_transforms',
        'standalone': 'candidates[i].features.fitted_transforms'}, 'typed_feature_location_changed')
    require(strict_json_equal(feature.get('log_skew'), {'type': ['boolean', 'array[string]'], 'default': False,
        'locations': {'child': 'candidates[i].overrides.features.log_skew',
                      'standalone': 'candidates[i].features.log_skew'},
        'is_fitted_numeric_kind': False,
        'meaning': 'separate existing train-skew-selected or explicit-column log feature; never a fitted_transforms.numeric.kind'}),
        'typed_log_feature_location_or_kind_changed')
    facts = payload.get('observed_facts', [])
    verified = payload.get('task', {}).get('research_contract') == 'verified_evidence_v1'
    cited = validate_evidence_claims({'evidence_claims': []}, facts, require=verified)
    require(all(error.get('reason') == 'missing_evidence_claims' for error in cited['errors']),
        'typed_citation_fact_catalogue_invalid')
    expected_claims = {'type': 'array', 'minItems': int(cited['claim_requirement_active']),
        'required_for': 'candidate/action; skip exempt',
        'items': {'type': 'object', 'required': ['fact_id', 'value'],
            'fact_id_source': 'observed_facts[*].fact_id',
            'value_source': 'exact typed copy',
            'value_types': ['number', 'string', 'boolean'], 'number_finite': True, 'null_allowed': False},
        'facts_available': cited['facts_available'], 'catalogue_basis': 'final_packed_observed_facts'}
    # Independent request projection: recipes establish identity, never a score.
    # The ordinary response-evidence validator above and in private readers is
    # unchanged. No source score is recovered and no response claim is rewritten.
    delivered = {row['fact_id']: row['value'] for row in facts}
    requested_parents = payload.get('parent_ids', [])
    parent_order = [item for item in requested_parents if isinstance(item, str)] if isinstance(requested_parents, list) else []
    visible = set(parent_order)
    recipe_catalogue = payload.get('measured_recipe_catalogue')
    if isinstance(recipe_catalogue, dict) and isinstance(recipe_catalogue.get('entries'), list):
        for row in recipe_catalogue['entries']:
            if isinstance(row, dict) and isinstance(row.get('trial_id'), str):
                visible.add(row['trial_id'])
    expected_claims['citation_scope'] = 'One relevant current fact suffices.'
    if visible:
        expected_claims['recipe_ids_without_score_fact'] = sorted(i for i in visible if i + ':score' not in delivered)
    require(strict_json_equal(constraints.get('evidence_claims'), expected_claims),
        'typed_citation_requirement_missing_or_changed')
    return {'schema': 'v41_rev19_typed_feature_prompt_proof_v1', 'passed': True,
        'validator_source_sha256': dict(FEATURE_CONTRACT_SOURCE_SHA256),
        'numeric_kind_enum': list(transforms._KINDS), 'citation_min_items': expected_claims['minItems'],
        'facts_available': expected_claims['facts_available'], 'provider_enforced_schema': False,
        'response_semantically_accepted_by_this_proof': False}


def atomic_planner_request_audit(events, planner):
    """One complete decision and an irreversible request-error boundary.

    This checks metadata semantics only. A correctly latched failed request is
    still a failed request; this proof never turns it into a successful model,
    complete feedback chain, or qualified terminal run.
    """
    errors, proofs = [], []
    requests = {}
    successful_responses = {}
    semantic_failures = []
    contexts = {}
    for event in events:
        if event.get("event") == "request_context":
            contexts.setdefault(event.get("call"), []).append(event)
    terminal = None
    failed_calls = set()
    for position, event in enumerate(events):
        kind, call, purpose = event.get("event"), event.get("call"), event.get("purpose")
        try:
            if kind == "request":
                require(terminal is None, "atomic_request_after_terminal_failure")
                require(type(call) is int and call > 0 and call not in requests,
                    "atomic_request_identity_ambiguous")
                require(type(event.get("retry")) is int and event["retry"] == 0,
                    "atomic_request_retry_forbidden")
                requests[call] = event
                if purpose == "planner":
                    values = contexts.get(call, [])
                    require(len(values) == 1 and values[0].get("purpose") == purpose,
                        "atomic_planner_context_missing_or_ambiguous")
                    payload = values[0].get("payload")
                    require(isinstance(payload, dict), "atomic_planner_payload_not_object")
                    constraint = payload.get("response_constraints")
                    require(isinstance(constraint, dict)
                        and type(constraint.get("max_candidates")) is int
                        and constraint["max_candidates"] in (0, 1)
                        and type(constraint.get("max_research_actions")) is int
                        and constraint["max_research_actions"] == 1
                        and constraint.get("response_unit") == "one_complete_decision",
                        "atomic_planner_delivered_constraints_invalid")
                    budget = payload.get("budget", {})
                    requested = budget.get("max_new_candidates", 1) if isinstance(budget, dict) else 1
                    expected = 0 if type(requested) is int and requested <= 0 else 1
                    require(constraint["max_candidates"] == expected,
                        "atomic_planner_candidate_budget_changed")
                    exact = planner._planner_response_constraints(payload)
                    require(all(constraint[k] == exact[k] for k in
                        ("max_candidates", "max_research_actions", "response_unit")),
                        "atomic_planner_exact_source_constraints_changed")
                    capabilities = constraint.get("parent_capabilities")
                    require(isinstance(capabilities, dict)
                        and strict_json_equal(capabilities, planner.build_parent_capabilities(payload)),
                        "atomic_parent_capabilities_missing_or_changed")
                    planner.assert_parent_capabilities(payload, capabilities)
                    typed_contract = typed_feature_response_contract_audit(payload, planner)
                    proofs.append({"call": call, "max_candidates": constraint["max_candidates"],
                        "max_research_actions": 1, "request_sha256": event.get("request_sha256"),
                        "typed_feature_contract": typed_contract})
            elif kind == "response":
                request = requests.get(call)
                require(isinstance(request, dict) and request.get("purpose") == purpose
                    and event.get("request_sha256") == request.get("request_sha256"),
                    "atomic_response_request_unbound")
                if event.get("status") in {"error", "failed", "timeout"}:
                    marker = event.get("terminal_request_failure")
                    require(isinstance(marker, dict) and set(marker) ==
                        {"call", "purpose", "request_sha256", "category", "recovery_kind", "automatic_retry"}
                        and marker.get("call") == call and marker.get("purpose") == purpose
                        and marker.get("request_sha256") == request.get("request_sha256")
                        and marker.get("recovery_kind") == event.get("recovery_kind")
                        and isinstance(marker.get("category"), str) and marker["category"]
                        and isinstance(marker.get("recovery_kind"), str) and marker["recovery_kind"]
                        and marker.get("automatic_retry") is False,
                        "atomic_terminal_failure_receipt_missing_or_changed")
                    failed_calls.add(call)
                    terminal = {"call": call, "purpose": purpose, "event_position": position,
                        "request_sha256": request.get("request_sha256")}
                elif event.get("status") == "ok" and purpose == "planner":
                    successful_responses[call] = event
                    parsed = planner._extract_json(event.get("response"))
                    require(isinstance(parsed, dict) and parsed
                        and set(parsed) <= {"candidates", "research_actions"},
                        "atomic_planner_root_schema_invalid")
                    canonical = canonical_planner_envelope(parsed)
                    values, actions = planner.validate_planner_envelope(parsed)
                    require(strict_json_equal(canonical, {key: values if key == "candidates" else actions for key in parsed}),
                        "atomic_singleton_exact_source_projection_differs")
                    expected_receipt = singleton_envelope_receipt(parsed)
                    require(strict_json_equal(expected_receipt, planner.planner_envelope_receipt(parsed))
                        and strict_json_equal(event.get("planner_envelope"), expected_receipt),
                        "atomic_singleton_response_receipt_missing_or_changed")
                    require(planner._response_schema("planner", parsed),
                        "atomic_planner_exact_source_schema_rejected")
                    constraint = contexts[call][0]["payload"]["response_constraints"]
                    require(len(values) <= constraint["max_candidates"],
                        "atomic_planner_zero_allowance_violated")
                elif event.get("status") == "ok":
                    successful_responses[call] = event
            elif kind == "semantic_admission_failure":
                marker = event.get("failure")
                require(isinstance(marker, dict) and set(marker) == {
                    "call", "purpose", "request_sha256", "request_bound", "stage", "category",
                    "reason", "automatic_retry", "proposal_index", "proposal_sha256", "error_sha256"},
                    "semantic_failure_receipt_missing_or_changed")
                failed_call = marker.get("call")
                request = requests.get(failed_call)
                require(marker.get("request_bound") is True and isinstance(request, dict)
                    and marker.get("purpose") == request.get("purpose")
                    and marker.get("request_sha256") == request.get("request_sha256")
                    and failed_call in successful_responses,
                    "semantic_failure_not_bound_to_successful_response")
                require(terminal is None and not semantic_failures
                    and marker.get("category") == "semantic_admission"
                    and marker.get("reason") in planner._FATAL_ADMISSION_REASONS
                    and marker.get("automatic_retry") is False
                    and marker.get("stage") in {"parser", "queue", "review", "code_validation"}
                    and (marker.get("proposal_index") is None or type(marker["proposal_index"]) is int)
                    and (marker.get("proposal_sha256") is None or isinstance(marker["proposal_sha256"], str)
                        and re.fullmatch(r"[0-9a-f]{64}", marker["proposal_sha256"]))
                    and isinstance(marker.get("error_sha256"), str)
                    and re.fullmatch(r"[0-9a-f]{64}", marker["error_sha256"])
                    and event.get("quality_measured") is False
                    and event.get("transport_outcome_modified") is False,
                    "semantic_failure_contract_invalid")
                require(isinstance(event.get("error"), str) and len(event["error"]) <= 1600,
                    "semantic_failure_error_metadata_invalid")
                if len(event["error"]) < 1600:
                    require(hashlib.sha256(event["error"].encode()).hexdigest() == marker["error_sha256"],
                        "semantic_failure_error_digest_changed")
                semantic_failures.append(copy.deepcopy(marker))
                failed_calls.add(failed_call)
                terminal = {"call": failed_call, "purpose": marker["purpose"], "event_position": position,
                    "request_sha256": marker["request_sha256"], "category": "semantic_admission"}
            elif kind == "proposal_rejection_feedback" and event.get("reason") in planner._FATAL_ADMISSION_REASONS:
                matches = [failure for failure in semantic_failures
                    if failure["call"] == event.get("proposal_call")
                    and failure["request_sha256"] == event.get("request_sha256")
                    and failure["reason"] == event.get("reason")
                    and failure["stage"] == event.get("stage")]
                require(len(matches) == 1, "semantic_rejection_missing_prior_terminal_receipt")
                marker = matches[0]
                if event.get("proposal_sha256") is not None:
                    require(marker["proposal_sha256"] == event["proposal_sha256"],
                        "semantic_rejection_proposal_digest_changed")
            elif kind == "request_outcome" and event.get("status") in {"error", "failed", "timeout"}:
                require(call in failed_calls and terminal is not None
                    and terminal["call"] == call and terminal["purpose"] == purpose
                    and terminal["request_sha256"] == event.get("request_sha256"),
                    "atomic_error_outcome_without_bound_terminal_receipt")
            elif kind == "proposals":
                accepted = event.get("accepted", [])
                require(isinstance(accepted, list), "atomic_proposals_not_array")
                for candidate in accepted:
                    provenance = candidate.get("proposal_provenance", {}) if isinstance(candidate, dict) else {}
                    require(provenance.get("call") not in failed_calls,
                        "atomic_failed_response_partially_admitted")
            elif kind == "research_action_proposed":
                action = event.get("action", {})
                evidence = action.get("evidence_audit", {}) if isinstance(action, dict) else {}
                require(evidence.get("call") not in failed_calls,
                    "atomic_failed_response_tool_partially_admitted")
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
            errors.append({"call": call, "event_position": position, "reason": str(exc)})
            # An invalid latch cannot allow a subsequent request to look safe.
            if kind == "semantic_admission_failure":
                marker = event.get("failure") if isinstance(event.get("failure"), dict) else {}
                terminal = {"call": marker.get("call"), "purpose": marker.get("purpose"),
                    "event_position": position, "request_sha256": marker.get("request_sha256"),
                    "category": "invalid_semantic_receipt"}
            elif kind in {"response", "request_outcome"} and event.get("status") in {"error", "failed", "timeout"}:
                failed_calls.add(call)
                terminal = {"call": call, "purpose": purpose, "event_position": position,
                    "request_sha256": event.get("request_sha256")}
    return {"passed": not errors, "errors": errors, "verified_planner_requests": proofs,
        "terminal_failure": terminal, "failed_calls": sorted(failed_calls),
        "semantic_admission_failures": semantic_failures,
        "request_retry_count_allowed": 0, "max_decisions_per_response": 1,
        "failed_requests_reclassified_as_success": False}


def native_json_wire_audit(events, planner, *, task, usage=None):
    """Reconstruct both request digests, not merely a declared policy flag.

The planner module must come from the exact validated ZIP. Only immutable
prompt rendering is called, never Planner construction, HTTP or fitting.
Failed responses remain failures, but their sent requests must still bind.
"""
    errors, proofs = [], []
    requests = [e for e in events if e.get("event") == "request"]
    configurations = [e for e in events if e.get("event") == "configuration"]
    config = configurations[0] if len(configurations) == 1 else {}
    try:
        with zipfile.ZipFile(ARCHIVE_PATH) as archive:
            require(hashlib.sha256(archive.read("frankenml_parent_contract.py")).hexdigest()
                == PARENT_CONTRACT_SOURCE_SHA256, "parent_capability_source_changed")
        require(len(configurations) == 1, "missing_or_ambiguous_wire_configuration")
        require(config.get("api_format") == "chat_completions" and config.get("sdk") == "AsyncOpenAI"
            and config.get("loop") == "adaptive", "unexpected_wire_runtime")
        require(config.get("wire_policy_requested") == "fast_json"
            and config.get("wire_policy_default") == "fast_json"
            and config.get("thinking_mode") == "default" and config.get("thinking_override_applied") is True,
            "configured_wire_policy_not_explicit_fast_json")
        require(config.get("features_enabled") is True and config.get("toolkit_enabled") is True,
            "wire_feature_or_tool_ablation")
        require(config.get("request_policy", {}).get("request_ceiling_seconds") == 120,
            "wire_request_ceiling_changed")
        require(requests, "no_native_json_requests")
    except (ValueError, TypeError, AttributeError) as exc:
        errors.append({"reason": str(exc)})
    owner = SimpleNamespace(task=task, loop=config.get("loop"),
        features_enabled=config.get("features_enabled"), toolkit_enabled=config.get("toolkit_enabled"))
    seen = set()
    for index, request in enumerate(requests):
        call, purpose = request.get("call"), request.get("purpose")
        try:
            require(type(call) is int and call > 0 and call not in seen, "duplicate_or_invalid_wire_call")
            seen.add(call)
            require(request.get("model_requested") == "mimo-v2.6-flash"
                and request.get("api_format") == "chat_completions", "native_wire_model_or_format_changed")
            require(request.get("wire_policy_requested") == "fast_json"
                and request.get("wire_policy_effective") == "fast_json"
                and request.get("wire_policy_reason") == "configured_policy"
                and request.get("response_format") == {"type": "json_object"}
                and request.get("thinking_override_applied") is True
                and request.get("thinking_mode") == "default", "native_json_policy_missing_or_changed")
            require(type(request.get("requested_output_tokens")) is int
                and 128 <= request["requested_output_tokens"] <= 8192
                and request.get("completion_limit_parameter") == "max_completion_tokens",
                "native_output_cap_missing_or_changed")
            require(type(request.get("request_timeout_seconds")) in (float, int)
                and 0 < request["request_timeout_seconds"] <= 120.001,
                "native_request_deadline_missing_or_changed")
            contexts = [e for e in events if e.get("event") == "request_context" and e.get("call") == call]
            require(len(contexts) == 1 and contexts[0].get("purpose") == purpose,
                "missing_or_ambiguous_native_request_context")
            content = json.dumps(contexts[0]["payload"], ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            payload_hash = hashlib.sha256(content.encode()).hexdigest()
            require(payload_hash == request.get("payload_sha256") == contexts[0].get("payload_sha256"),
                "native_payload_digest_mismatch")
            retry, hint = request.get("retry"), ""
            require(type(retry) is int and retry == 0, "native_atomic_request_retry_forbidden")
            message = content + hint
            require(hashlib.sha256(message.encode()).hexdigest() == request.get("message_sha256"),
                "native_message_digest_mismatch")
            system = planner.Planner._system(owner, purpose)
            body = {"model": "mimo-v2.6-flash", "messages": [
                {"role": "system", "content": system}, {"role": "user", "content": message}],
                "response_format": {"type": "json_object"}, "thinking": {"type": "disabled"},
                "max_completion_tokens": request["requested_output_tokens"]}
            serialized = json.dumps(body, ensure_ascii=False, allow_nan=False)
            native = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
            require(hashlib.sha256(serialized.encode()).hexdigest() == request.get("request_sha256"),
                "native_request_body_digest_mismatch")
            require(request.get("wire_body_digest_format") == "json_utf8_sorted_keys_compact_v1"
                and hashlib.sha256(native.encode()).hexdigest() == request.get("wire_body_sha256"),
                "canonical_native_wire_digest_mismatch")
            require(request.get("input_characters") == len(message)
                and request.get("prompt_characters") == len(system) + len(message), "native_prompt_length_mismatch")
            proofs.append({"call": call, "purpose": purpose, "retry": retry,
                "request_sha256": request["request_sha256"], "wire_body_sha256": request["wire_body_sha256"]})
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
            errors.append({"call": call, "reason": str(exc)})
    atomic = atomic_planner_request_audit(events, planner)
    errors.extend(atomic["errors"])
    if usage is not None:
        if not (usage.get("wire_policy_requested") == "fast_json"
                and usage.get("wire_policy_effective") == "fast_json"
                and usage.get("response_format") == {"type": "json_object"}
                and usage.get("thinking_override_applied") is True):
            errors.append({"reason": "native_wire_summary_mismatch"})
    return {"passed": not errors, "errors": errors, "verified_requests": proofs,
        "request_count": len(requests), "atomic_planner_contract": atomic,
        "native_policy": "fast_json_with_explicit_disabled_thinking",
        "output_token_ceiling": 8192, "request_seconds_ceiling": 120,
        "sdk_retries": 0, "sdk_retries_evidence": "exact-release transport source pin",
        "historical_failures_waived": False}


def prefit_rejection_audit(work, *, strict_json, primary_split_hash):
    """Affirmative metadata consistency, never a waiver for a worker exception.

    The exact archive separately binds the producer. No data, model or prediction
    values are read; the resource count arithmetic and absent training/artifacts
    are checked against the saved request, successful worker exit and journal.
    """
    work=Path(work).resolve(); errors=[]; proofs=[]; hashes={}
    def read(path):
        path=Path(path).resolve()
        require(path.is_relative_to(work) and path.suffix in {".json", ".jsonl"}, "unsafe_prefit_metadata_path")
        raw=path.read_bytes();hashes[str(path)]=hashlib.sha256(raw).hexdigest()
        return [strict_json(line) for line in raw.decode().splitlines() if line.strip()] if path.suffix==".jsonl" else strict_json(raw.decode())
    journal=read(work/'events.jsonl')
    trial_rows=read(work/'trials.json')
    require(isinstance(trial_rows,list) and all(isinstance(row,dict) and isinstance(row.get('trial_id'),str) for row in trial_rows)
        and len({row['trial_id'] for row in trial_rows})==len(trial_rows),'ambiguous_prefit_trial_index')
    indexed={row['trial_id']:row for row in trial_rows}
    def admission_check(report):
        require(isinstance(report,dict) and report.get('status')=='rejected'
            and report.get('quality_measured') is False and isinstance(report.get('reason'),str)
            and report['reason'], 'prefit_rejection_reason_unproved')
        if report.get('kind')=='gaussian_dense_cells':
            require(report.get('preparation_completed') is True and report.get('fit_only_preprocessing') is True
                and report.get('supervised_estimator_fits')==0 and report.get('cleaning_detector_fits')==0
                and report.get('maximum_dense_cells')==8000000, 'resource_rejection_not_estimator_free')
            width=report.get('encoded_features');parts=report.get('partitions')
            require(type(width) is int and width>0 and isinstance(parts,list) and parts
                and all(type(p.get('rows')) is int and p['rows']>=0 and p.get('encoded_features')==width
                    and p.get('dense_cells')==p['rows']*width for p in parts)
                and any(p['dense_cells']>8000000 for p in parts), 'resource_rejection_arithmetic_unproved')
        elif report.get('kind')=='oof_plan':
            require(type(report.get('created_folds')) is int and 0<=report['created_folds']<2
                and report.get('required_minimum_folds')==2 and report.get('new_model_fits')==0
                and isinstance(report.get('source_hash'),str) and re.fullmatch('[a-f0-9]{64}',report['source_hash']),
                'oof_rejection_not_bound_or_unavailable')
        else: raise ValueError('unknown_prefit_rejection_kind')
    for directory in ('trials','research_fits','refits','screen_fits'):
        for path in sorted((work/directory).glob('*/evidence.json')):
            row=read(path)
            if row.get('status')!='rejected': continue
            identity=row.get('trial_id')
            try:
                require(identity==path.parent.name and str(path.parent.resolve())==row.get('path'), 'prefit_trial_path_unbound')
                require(row.get('training_started') is False and row.get('training_completed') is False
                    and row.get('score') is None and row.get('utility') is None and not row.get('failure'),
                    'prefit_rejection_contains_training_or_failure')
                require(row.get('split_hash')==primary_split_hash if row.get('purpose')=='primary_search' else
                    row.get('split_hash')=='full_training' or bool(re.fullmatch('[a-f0-9]{64}',str(row.get('split_hash')))),
                    'prefit_split_identity_invalid')
                require(not (path.parent/'predictions.npz').exists() and not (path.parent/'model.pkl').exists(),
                    'prefit_rejection_has_trained_artifacts')
                candidate=read(path.parent/'candidate.json');require(candidate==row.get('candidate'), 'prefit_candidate_changed')
                if directory=='trials':require(indexed.get(identity)==row,'prefit_saved_trial_differs')
                admission_check(row.get('admission'))
                if row['admission']['kind']=='gaussian_dense_cells':
                    scope=row['admission'].get('scope')
                    if scope=='whole_recipe':require(candidate.get('family')=='gaussian_nb','resource_rejection_family_mismatch')
                    else:
                        match=re.fullmatch(r'member_(\d+)/(?:full|oof_\d+)',str(scope))
                        members=candidate.get('ensemble',{}).get('members',[])
                        require(candidate.get('family')=='llm_ensemble' and match is not None
                            and int(match[1])<len(members) and members[int(match[1])].get('recipe',{}).get('family')=='gaussian_nb',
                            'resource_rejection_member_scope_mismatch')
                else:
                    spec=candidate.get('ensemble',{})
                    require(candidate.get('family')=='llm_ensemble' and (spec.get('method')=='stack'
                        or spec.get('method')=='blend' and spec.get('weight_mode','fixed')=='oof'),
                        'oof_rejection_recipe_does_not_require_oof')
                mirrors=[e for e in journal if e.get('event')=='trial_rejected' and e.get('trial_id')==identity]
                require(len(mirrors)==1 and mirrors[0].get('status')=='rejected'
                    and mirrors[0].get('training_started') is False and mirrors[0].get('training_completed') is False
                    and mirrors[0].get('quality_measured') is False
                    and mirrors[0].get('worker_started')==row.get('worker_started'), 'prefit_rejection_journal_unbound')
                if row.get('worker_started') is True:
                    request=read(path.parent/'request.json');result=read(path.parent/'result.json');execution=read(path.parent/'execution.json')
                    trusted=copy.deepcopy(candidate);trusted.pop('feature_code',None)
                    for member in trusted.get('ensemble',{}).get('members',[]):member['recipe'].pop('feature_code',None)
                    require(request.get('candidate')==trusted and execution==row.get('execution')
                        and execution.get('status')=='ok' and type(execution.get('returncode')) is int
                        and execution['returncode']==0, 'prefit_worker_request_or_execution_unbound')
                    require(result.get('status')=='rejected' and result.get('preparation_completed') is True
                        and row.get('preparation_completed') is True and result.get('training_started') is False
                        and result.get('training_completed') is False and result.get('prediction_artifacts_created') is False
                        and result.get('request_sha256')==file_sha(path.parent/'request.json')
                        and result.get('admission')==row['admission'], 'prefit_worker_result_unbound')
                    isolation=result.get('isolation')
                    require(isinstance(isolation,dict) and isolation==row.get('worker_isolation')
                        and all(isolation.get(flag) is True for flag in ('sandboxed','filesystem_isolated','network_isolated')),
                        'prefit_worker_isolation_unproved')
                else:
                    require(row.get('worker_started') is False and row['admission']['kind']=='oof_plan'
                        and not (path.parent/'execution.json').exists() and not (path.parent/'result.json').exists(),
                        'controller_rejection_not_pre_worker')
                proofs.append({'trial_id':identity,'kind':row['admission']['kind'],'worker_started':row['worker_started']})
            except (ValueError,TypeError,KeyError,AttributeError) as exc:errors.append({'trial_id':identity,'reason':str(exc)})
    return {'passed':not errors,'errors':errors,'verified':proofs,'source_snapshot_sha256':hashes,
        'historical_failures_waived':False,'scope':'Source-bound metadata consistency; no quality or independent feature-width claim'}


def audit_attempt(directory, job, plan, *, base):
    verify_dependencies()
    legacy = _base()
    audit = legacy.audit_attempt(directory, job, plan, base=base)
    work = base.safe_work(audit["report"], Path(directory) / "task")
    consumer = legacy.consumer_module()
    events = [consumer.strict_json(line) for line in (work / "llm_events.jsonl").read_text().splitlines() if line.strip()]
    contexts = [e["payload"]["task"] for e in events if e.get("event") == "request_context"
        and isinstance(e.get("payload"), dict) and isinstance(e["payload"].get("task"), dict)]
    require(contexts and all(task == contexts[0] for task in contexts), "native_wire_task_context_missing_or_changed")
    archive = plan["archives"][job["arm"]]
    with consumer.archive_modules(archive["path"], ARCHIVE_SHA256["v41"]) as (_, planner):
        proof = native_json_wire_audit(events, planner, task=contexts[0], usage=audit["activity"]["llm_usage"])
    audit["native_json_wire_audit"] = proof
    audit["checks"]["native_json_wire_integrity"] = proof["passed"]
    contract=consumer.strict_json(Path(plan['contracts'][job['attempt_id']]['path']).read_text())
    rejected=prefit_rejection_audit(work,strict_json=consumer.strict_json,primary_split_hash=contract['common_split']['engine_split_hash'])
    audit['prefit_rejection_audit']=rejected
    audit['checks']['prefit_rejection_integrity']=rejected['passed']
    audit["passed"] = all(audit["checks"].values())
    audit["actual_llm_treatment"]["gates"]["native_json_wire_integrity"] = proof["passed"]
    audit["actual_llm_treatment"]["gates"]["prefit_rejection_integrity"] = rejected['passed']
    audit["actual_llm_treatment"]["passed"] = all(audit["actual_llm_treatment"]["gates"].values())
    audit["activity"]["trained_llm_treatment_received"] = audit["actual_llm_treatment"]["passed"]
    audit["v41_tools_audit"] = copy.deepcopy(audit["v36_tools_audit"])
    audit["qualifier_source_sha256"] = file_sha(__file__)
    audit["qualification_dependency_sha256"] = copy.deepcopy(DEPENDENCY_SHA256)
    audit["v41_inheritance"] = {"qualifier_source_sha256": PREDECESSOR_SHA256,
        "archive_only_private_discriminator_extension": False,
        "reviewed_prefit_admission_source_pins": dict(PREFLIGHT_SOURCE_SHA256),
        "eight_other_atomic_source_pins_unchanged": True, "frozen_predecessor_changed": False,
        "all_predecessor_failures_preserved": True}
    return audit
