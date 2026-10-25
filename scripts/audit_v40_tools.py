"""Exact-release V40 qualifier; metadata only and no historical FAIL waiver.

The full V36 qualifier runs in a fresh, hash-pinned namespace. Its production
checks are unchanged; only the reviewed archive discriminator is extended to
V40. A mandatory additional proof reconstructs the native JSON-mode request.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_PATH = ROOT / "submissions/frankenml_solution_v40_rev1_lossless_context_candidate_flat.zip"
PREDECESSOR = ROOT / "scripts/audit_v36_tools.py"
PREDECESSOR_SHA256 = "95a7314457d422bb393ed39a7b56bcd641a9220e556b2abdb3613b18f85a1f12"
ARCHIVE_SHA256 = {"v40": "eb03cc55d8a6ed32e9597b88263b2b31e3eb45e667a8a97d4afd55bc2df981c3"}
ARCHITECTURES = {"v40": "sequential_v35"}
QUALIFIER_API_VERSION = 1
FULL_RUN_QUALIFIER = True


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _base():
    require(file_sha(PREDECESSOR) == PREDECESSOR_SHA256, "v36_qualifier_source_changed")
    spec = importlib.util.spec_from_file_location("_v40_private_pinned_v36", PREDECESSOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ARCHIVE_SHA256 = dict(ARCHIVE_SHA256)
    module.ARCHITECTURES = dict(ARCHITECTURES)
    original = module.load_pinned

    def load_pinned(path, name):
        value = original(path, name)
        if Path(path).resolve() == ROOT / "scripts/audit_v36_atomic_ensemble.py":
            # Its exact nine implementation pins still have to match V40.
            # The sole accepted archive is this reviewed successor, not V36.
            value.V36_ARCHIVE_SHA256 = ARCHIVE_SHA256["v40"]
            value.ALLOWED_ARCHIVES = {ARCHIVE_SHA256["v40"]}
        if Path(path).resolve() == ROOT / "versions/v36_component_quality/scripts/audit_v36_tool_reader.py":
            prior_match = value._normalization_match
            value._v40_normalization_proofs = []
            def match(raw, accepted, trials, events, modern):
                if prior_match(raw, accepted, trials, events, modern): return True
                proof = fitted_order_normalization_proof(raw, accepted, trials, events, modern, value)
                if proof["passed"] and proof not in value._v40_normalization_proofs:
                    value._v40_normalization_proofs.append(proof)
                return proof["passed"]
            value._normalization_match = match
            prior_audit = value.audit_run
            def audit_run(*args, **kwargs):
                result = prior_audit(*args, **kwargs)
                result["v40_fitted_order_normalization"] = {"proofs": copy.deepcopy(value._v40_normalization_proofs),
                    "scope": "Exact source-bound deterministic declaration sorting and absent numeric=[] only",
                    "raw_legacy_failures_preserved": True, "missing_provenance_waived": False}
                return result
            value.audit_run = audit_run
        return value
    module.load_pinned = load_pinned
    return module


_interface = _base()
DEPENDENCY_SHA256 = {**_interface.DEPENDENCY_SHA256, str(PREDECESSOR): PREDECESSOR_SHA256,
    str(ROOT / "scripts/audit_v37_tools.py"): "b004df8249f3598ce3279badeca04182623ce3db328d47327235986afe294c22",
    str(ROOT / "scripts/audit_v38_tools.py"): "81186b7428b4b2c0359cf20e38d2f7d03380c260d0abea720b682bb05e19f47c",
    str(ROOT / "scripts/audit_v39_tools.py"): "cbfdcca06bed5f4625aebfa8431ffedbc7eb5e432e83b09d29587b7f3d90b7fe"}
REQUIRED_CHECKS = (*_interface.REQUIRED_CHECKS, "native_json_wire_integrity")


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


def fitted_order_normalization_proof(raw, accepted, trials, events, modern, tools):
    """Only deterministic fitted-transform ordering and absent numeric=[] receipt.

No changed value, added transform, merged group, generated code, ancestry,
claim, parameter or missing provenance is repaired by this independent proof.
The exact ZIP resolver and validator must reproduce the independent projection.
"""
    try:
        require(isinstance(raw, dict) and isinstance(accepted, dict), "invalid_transform_proposal")
        receipt, evidence = accepted.get("proposal_provenance"), accepted.get("evidence_audit")
        require(isinstance(receipt, dict) and isinstance(evidence, dict), "missing_transform_provenance")
        require(receipt.get("schema_version") == 1 and receipt.get("stage") == "planner_acceptance_before_queue"
            and receipt.get("documented_normalizations") == [], "unexpected_transform_receipt_scope")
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
        original = resolved.get("features", {}).get("fitted_transforms")
        require(isinstance(original, dict) and set(original) <= {"numeric", "groups"}
            and isinstance(original.get("groups"), list), "transform_projection_scope_invalid")
        expected = copy.deepcopy(original)
        expected.setdefault("numeric", [])
        require(isinstance(expected["numeric"], list), "transform_numeric_invalid")
        expected["numeric"].sort(key=lambda s: (s["column"], s["kind"]))
        for group in expected["groups"]:
            group["by"] = sorted(group["by"])
            group["columns"] = sorted(group["columns"])
        expected["groups"].sort(key=lambda s: (tuple(s["by"]), tuple(s["statistics"])))
        projected = copy.deepcopy(resolved); projected["features"]["fitted_transforms"] = expected
        require(not modern.exact(original, expected) and modern.exact(projected, normalized),
            "transform_change_outside_order_or_empty_numeric")
        with consumer_module().archive_modules(ARCHIVE_PATH, ARCHIVE_SHA256["v40"]) as (_, planner):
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
            "rule": "fitted_transform_declaration_order_and_absent_empty_numeric_only",
            "archive_sha256": ARCHIVE_SHA256["v40"], "raw_proposal_sha256": receipt["raw_proposal_sha256"],
            "resolved_recipe_sha256": receipt["resolved_recipe_sha256"], "normalized_recipe_sha256": receipt["normalized_recipe_sha256"]}
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError) as exc:
        return {"passed": False, "reason": str(exc)}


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
        require(len(configurations) == 1, "missing_or_ambiguous_wire_configuration")
        require(config.get("api_format") == "chat_completions" and config.get("sdk") == "AsyncOpenAI"
            and config.get("loop") == "adaptive", "unexpected_wire_runtime")
        require(config.get("wire_policy_requested") == "json_mode"
            and config.get("wire_policy_default") == "json_mode"
            and config.get("thinking_mode") == "default" and config.get("thinking_override_applied") is False,
            "configured_wire_policy_not_default_reasoning_json")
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
            require(request.get("wire_policy_requested") == "json_mode"
                and request.get("wire_policy_effective") == "json_mode"
                and request.get("wire_policy_reason") == "configured_policy"
                and request.get("response_format") == {"type": "json_object"}
                and request.get("thinking_override_applied") is False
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
            require(type(retry) is int and 0 <= retry <= 2, "native_retry_index_invalid")
            if retry:
                require(index > 0 and requests[index - 1].get("retry") == retry - 1
                    and requests[index - 1].get("purpose") == purpose
                    and requests[index - 1].get("role_deadline_monotonic") == request.get("role_deadline_monotonic"),
                    "native_retry_not_same_bounded_role")
                previous = requests[index - 1]
                responses = [e for e in events if e.get("event") == "response"
                    and e.get("call") == previous["call"] and e.get("request_sha256") == previous.get("request_sha256")]
                require(len(responses) == 1 and responses[0].get("status") == "error"
                    and responses[0].get("recovery_kind") == "schema", "native_retry_without_schema_failure")
                failure = responses[0]
                require(isinstance(failure.get("error"), str) and isinstance(failure.get("response_excerpt"), str),
                    "native_retry_failure_metadata_missing")
                hint = "\nThe previous response was rejected: " + failure["error"][:500] + ". "
                if purpose == "planner":
                    hint += planner._planner_retry_contract(failure["response_excerpt"],
                        task_type=task.get("task_type"), toolkit_enabled=owner.toolkit_enabled)
                else:
                    hint += planner._output_contract(purpose, owner.toolkit_enabled, task.get("task_type")) + " No analysis or prose."
            message = content + hint
            require(hashlib.sha256(message.encode()).hexdigest() == request.get("message_sha256"),
                "native_message_digest_mismatch")
            system = planner.Planner._system(owner, purpose)
            body = {"model": "mimo-v2.6-flash", "messages": [
                {"role": "system", "content": system}, {"role": "user", "content": message}],
                "response_format": {"type": "json_object"}, "max_completion_tokens": request["requested_output_tokens"]}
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
    if usage is not None:
        if not (usage.get("wire_policy_requested") == "json_mode"
                and usage.get("wire_policy_effective") == "json_mode"
                and usage.get("response_format") == {"type": "json_object"}
                and usage.get("thinking_override_applied") is False):
            errors.append({"reason": "native_wire_summary_mismatch"})
    return {"passed": not errors, "errors": errors, "verified_requests": proofs,
        "request_count": len(requests), "native_policy": "json_mode_with_default_reasoning",
        "output_token_ceiling": 8192, "request_seconds_ceiling": 120,
        "sdk_retries": 0, "sdk_retries_evidence": "exact-release transport source pin",
        "historical_failures_waived": False}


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
    with consumer.archive_modules(archive["path"], ARCHIVE_SHA256["v40"]) as (_, planner):
        proof = native_json_wire_audit(events, planner, task=contexts[0], usage=audit["activity"]["llm_usage"])
    audit["native_json_wire_audit"] = proof
    audit["checks"]["native_json_wire_integrity"] = proof["passed"]
    audit["passed"] = all(audit["checks"].values())
    audit["actual_llm_treatment"]["gates"]["native_json_wire_integrity"] = proof["passed"]
    audit["actual_llm_treatment"]["passed"] = all(audit["actual_llm_treatment"]["gates"].values())
    audit["activity"]["trained_llm_treatment_received"] = audit["actual_llm_treatment"]["passed"]
    audit["v40_tools_audit"] = copy.deepcopy(audit["v36_tools_audit"])
    audit["qualifier_source_sha256"] = file_sha(__file__)
    audit["qualification_dependency_sha256"] = copy.deepcopy(DEPENDENCY_SHA256)
    audit["v40_inheritance"] = {"qualifier_source_sha256": PREDECESSOR_SHA256,
        "archive_only_private_discriminator_extension": True, "frozen_predecessor_changed": False,
        "all_predecessor_failures_preserved": True}
    return audit
