"""Exact-release V41 full fitted-transform canonicalization observer; metadata only and no historical FAIL waiver.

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
ARCHIVE_PATH = ROOT / "submissions/frankenml_solution_v41_rev9_openrouter_reasoning_candidate_flat.zip"
PREDECESSOR = ROOT / "scripts/audit_v36_tools.py"
PREDECESSOR_SHA256 = "95a7314457d422bb393ed39a7b56bcd641a9220e556b2abdb3613b18f85a1f12"
ARCHIVE_SHA256 = {"v41": "1ac820824b978dd40994eba2eae8435daf642466d9e82f30d360920c83e62f16"}
ARCHITECTURES = {"v41": "sequential_v35"}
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


def _base():
    require(file_sha(PREDECESSOR) == PREDECESSOR_SHA256, "v36_qualifier_source_changed")
    spec = importlib.util.spec_from_file_location("_v41_rev9_private_pinned_v36", PREDECESSOR)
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
            prior_match = value._normalization_match
            value._v41_rev9_normalization_proofs = []
            def match(raw, accepted, trials, events, modern):
                if prior_match(raw, accepted, trials, events, modern): return True
                proof = fitted_order_normalization_proof(raw, accepted, trials, events, modern, value)
                if proof["passed"] and proof not in value._v41_rev9_normalization_proofs:
                    value._v41_rev9_normalization_proofs.append(proof)
                return proof["passed"]
            value._normalization_match = match
            prior_audit = value.audit_run
            def audit_run(*args, **kwargs):
                result = prior_audit(*args, **kwargs)
                result["v41_rev9_fitted_order_normalization"] = {"proofs": copy.deepcopy(value._v41_rev9_normalization_proofs),
                    "scope": "Exact source-bound fitted defaults, numeric coercion, ordering, equivalent group merging and empty omission",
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
    if usage is not None:
        if not (usage.get("wire_policy_requested") == "fast_json"
                and usage.get("wire_policy_effective") == "fast_json"
                and usage.get("response_format") == {"type": "json_object"}
                and usage.get("thinking_override_applied") is True):
            errors.append({"reason": "native_wire_summary_mismatch"})
    return {"passed": not errors, "errors": errors, "verified_requests": proofs,
        "request_count": len(requests), "native_policy": "fast_json_with_explicit_disabled_thinking",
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
