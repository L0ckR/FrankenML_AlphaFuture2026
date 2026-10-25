"""Full source-bound V36 run qualifier, metadata only.

Historical readers execute in fresh source-pinned namespaces. Their raw FAIL
verdicts remain in the returned report. Only independently verified new fact
namespaces and atomic builtin recipes can resolve enumerated schema errors.
This module never reads outer labels or prediction values, fits a model,
contacts a provider, rewrites an attempt, or changes frozen predecessor code.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "scripts"
QUALIFIER_API_VERSION = 1
FULL_RUN_QUALIFIER = True
ARCHIVE_SHA256 = {'v36': '1a3fe5fe4906dcac0a24189046eb629aa952f6481be81f05dc597b5926ee1a54'}
ARCHITECTURES = {"v36": "sequential_v35"}
REQUIRED_CHECKS = ("report_exists", "source_exact_archive", "input_exact_manifest",
    "split_exact_constructor", "effective_config_exact_job", "trained_publication_provenance",
    "prediction_contract", "runtime_prediction_hash", "exact_live_provider_wire",
    "llm_proposal_training_feedback", "research_evidence_integrity", "repair_provenance",
    "ensemble_evidence_integrity", "selected_ancestry_integrity", "confirmation_refit_integrity",
    "synchronous_sequential_execution", "component_publication_integrity")
# Literal reviewed identities, never computed from mutable source at import.
DEPENDENCY_SHA256 = {'/home/lockr/projects/FrankenML_AlphaFuture2026/experiments/v21_rev1_quick_20261022/comparison_plan.json': '712de0d98803c0ce28f91cccbfddc78c9f736b3471ab3e1ca5620bc88c9ce5b2', '/home/lockr/projects/FrankenML_AlphaFuture2026/.local_setup/v21_audit_compat/legacy_adapter.py': '2a4423a7e0de0a7d0c399a47d4623a83f1f0e3d1671431b21b0074cd63572958', '/home/lockr/projects/FrankenML_AlphaFuture2026/.local_setup/v21_audit_compat/research_adapter.py': '7f39d1c94ffddcb252c8701b5db9924ef006cfd12c69075edd2e5f865a703010', '/home/lockr/projects/FrankenML_AlphaFuture2026/.local_setup/v21_audit_compat/v20_adapter.py': '1b42613acb2651de0eaf12cfab7b27612e3472e019073cab73db8891a153a751', '/home/lockr/projects/FrankenML_AlphaFuture2026/.local_setup/v21_threadfix_release/scripts/benchmark_v21_automl.py': '89affbcde75277fdd15d0cd8c2ee82e11d78e1d4338ed2a55ba2b050ad4c7902', '/home/lockr/projects/FrankenML_AlphaFuture2026/.local_setup/v21_threadfix_release/scripts/prepare_v21_comparison_inputs.py': 'cf81663d04e655d61da37b2b4be58fc38613770845db6de6c1e004562104b40f', '/home/lockr/projects/FrankenML_AlphaFuture2026/.local_setup/v21_threadfix_release/scripts/run_external_benchmark.py': '31652a086fba1cbf978e2a353b0941771327a336176935e9c007e833d4d2944d', '/home/lockr/projects/FrankenML_AlphaFuture2026/.local_setup/v21_threadfix_release/scripts/run_v15_llm_benchmark.py': 'a0ee80fb4fe224e03f169968901ba8e2f06f3cb45bd4533fd2d9f50902b9a529', '/home/lockr/projects/FrankenML_AlphaFuture2026/.local_setup/v21_threadfix_release/scripts/run_v16_transfer.py': '54acc386a36144e12abca3d2952f482c7ade24b59245a9e8da7b1a3a65124758', '/home/lockr/projects/FrankenML_AlphaFuture2026/.local_setup/v21_threadfix_release/scripts/run_v21_agent_comparison.py': '63d911eeb55c76331ef3a317e93123bbbb4a64369b894982435844b9c310e05c', '/home/lockr/projects/FrankenML_AlphaFuture2026/.local_setup/v21_threadfix_release/scripts/seal_v21_runtime.py': '0cefe71e13826fc77af298d33913022313ce9e7432e5bc4e08951cd98e34649a', '/home/lockr/projects/FrankenML_AlphaFuture2026/.local_setup/v21_threadfix_release/scripts/summarize_v13_benchmark.py': '1fe7e1267295fbbccbf333e0964d9a546f31644003ff404e5327d1bef56f394f', '/home/lockr/projects/FrankenML_AlphaFuture2026/.local_setup/v21_threadfix_release/scripts/v19_benchmark_adapter.py': '62cbf3a22f1c9e1b67a3cf5e6f264662a5ce07ae8552c0fc8b50415de49203b5', '/home/lockr/projects/FrankenML_AlphaFuture2026/.local_setup/v21_threadfix_release/scripts/v20_benchmark_adapter.py': '0c92d582b87bc7dd69fa672a19bdbb73f5cea9462fc6a205c42e580354a2866b', '/home/lockr/projects/FrankenML_AlphaFuture2026/official/requirements.txt': '9173b0388532fbd2a709e4f4b3029e3b9ccab685fce43a85261ffa1ba95efbe6', '/home/lockr/projects/FrankenML_AlphaFuture2026/scripts/audit_v25_context_erratum.py': 'aeca35d0c8b429a15e5bdcf65b1da22ac944dac4101cf1924c0f634253338d2a', '/home/lockr/projects/FrankenML_AlphaFuture2026/scripts/audit_v27_ensembles.py': '2b434976eef96b4a5ebed7bf9d57106e0c963853f9bd1abc44902e6c23a8f98f', '/home/lockr/projects/FrankenML_AlphaFuture2026/scripts/audit_v27_failure_feedback.py': '6e4aa114fa24f7fad148663ccd8bb10f590bb1a4c055906c6371e28cc127c7a8', '/home/lockr/projects/FrankenML_AlphaFuture2026/scripts/audit_v28_integrity.py': '26afe18c0a8ebe74dc62bf890ffe9e23f9c7d2b35c4d03f577191f1fc889ec47', '/home/lockr/projects/FrankenML_AlphaFuture2026/scripts/audit_v29_compatibility.py': 'cb9bcd1deea97a230df48e565d4f0113b09557433e9d1cb90f6403db380624dc', '/home/lockr/projects/FrankenML_AlphaFuture2026/scripts/audit_v29_tools.py': 'b4514abd474b3fe186f0e923e61cd688125365a9055563ae6087e8ab95066549', '/home/lockr/projects/FrankenML_AlphaFuture2026/scripts/audit_v30_tools.py': '7102f503cf8ed5ab6b8afb27ad9e7ea8f2975beb2d1c44b28b0daf9d7b1b87aa', '/home/lockr/projects/FrankenML_AlphaFuture2026/scripts/audit_v32_tools.py': '2f1655c3994672a0ba90d2bef6a8e1b203ee40644f21506792ddd727405168b2', '/home/lockr/projects/FrankenML_AlphaFuture2026/scripts/audit_v36_atomic_ensemble.py': 'f2f7d4a7e0ae94678a397cc5154b3587e4fd8ebf776a18ae997a867f792088ce', '/home/lockr/projects/FrankenML_AlphaFuture2026/scripts/prepare_v25_holdout.py': 'bd31f71330e0c2388445ff188efbf3a38870495da207c3fe4e2295cc819a4886', '/home/lockr/projects/FrankenML_AlphaFuture2026/scripts/prepare_v26_constructor.py': '6907ffea508889805b01a4dc99fcfb463d8b0577f9fc569a284bfe0a9b3cbfca', '/home/lockr/projects/FrankenML_AlphaFuture2026/scripts/prepare_v26_holdout.py': 'cb78c2ef27275cba54e00180eb62e88f56b96b34a218fb82d24f4e4bf57eb6df', '/home/lockr/projects/FrankenML_AlphaFuture2026/scripts/probe_v30_provider.py': '98acb2ce4d2985b294b71af65d8bf5e97b14c4bc6d2fc900354acc30b46ff058', '/home/lockr/projects/FrankenML_AlphaFuture2026/scripts/run_v22_llm_selection.py': 'b1bd75ee5e5d352e2dbefcb79b4154e07b5b63f49cfe2a8a289731a1f34cf2f0', '/home/lockr/projects/FrankenML_AlphaFuture2026/scripts/run_v25_subset_comparison.py': '3241b7bdd4f4929d1775de78316eea9fa54a68aec64f630c3baca79cd19edf46', '/home/lockr/projects/FrankenML_AlphaFuture2026/scripts/run_v26_comparison.py': '34ea06abe6fa1c812762482f2ba09944a02cfea7043c7c3d4b10ce9bb99f3516', '/home/lockr/projects/FrankenML_AlphaFuture2026/scripts/run_v28_comparison.py': '4358892eb4669b3e49a7d857fcf39f0b1286baf622fbdb361109ac7bf6db3bc6', '/home/lockr/projects/FrankenML_AlphaFuture2026/scripts/run_v29_comparison.py': '68911dba5c9da0a592be4f8ebec5ac60627779185014368ca8a4749c430037a0', '/home/lockr/projects/FrankenML_AlphaFuture2026/scripts/run_v30_comparison.py': 'bb6253e38c758228643d81733309157f2f8ee91f36eb6426d7638e9b8538c703', '/home/lockr/projects/FrankenML_AlphaFuture2026/scripts/run_v32_comparison.py': '5039d6004da0a302744d3fb5828444d9f86d0f0dc4d51be92b87d7dc2bed79fb', '/home/lockr/projects/FrankenML_AlphaFuture2026/scripts/seal_v21_runtime.py': '0cefe71e13826fc77af298d33913022313ce9e7432e5bc4e08951cd98e34649a', '/home/lockr/projects/FrankenML_AlphaFuture2026/scripts/v19_benchmark_adapter.py': '62cbf3a22f1c9e1b67a3cf5e6f264662a5ce07ae8552c0fc8b50415de49203b5', '/home/lockr/projects/FrankenML_AlphaFuture2026/versions/v33_adaptive_evidence/scripts/audit_v33_secondary_provenance.py': '9cfeca8926404d4c1eb62cb612fe3d270336906b3cfb3a17618bc635414d3261', '/home/lockr/projects/FrankenML_AlphaFuture2026/versions/v36_component_quality/scripts/audit_v36_tool_reader.py': 'f12d30c2e6f50b72f80d814959422ee29917876414d556832acb977e9a6db4eb', '/home/lockr/projects/FrankenML_AlphaFuture2026/versions/v36_component_quality/scripts/resource_contract.py': '10cc17935909ca8c82ee755eac77bc23c022a8519736bac2ad292a01f59cd51f'}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def exact(left, right):
    return canonical(left) == canonical(right)


def source_inventory_audit(task, archive):
    """No extra importable root module may accompany the exact flat release."""
    with zipfile.ZipFile(archive["path"]) as zipped:
        names = zipped.namelist()
        require(names and len(names) == len(set(names)) and all(
            Path(name).name == name and name.endswith(".py") for name in names), "archive_not_unique_flat_python")
        expected = {name: hashlib.sha256(zipped.read(name)).hexdigest() for name in names}
    require(exact(archive.get("source_files"), expected), "archive_source_inventory_not_bound")
    actual = {path.name: file_sha(path) for path in Path(task).glob("*.py") if path.is_file()}
    return {"passed": exact(actual, expected), "expected": expected, "actual": actual}


def load_pinned(path, name):
    path = Path(path).resolve()
    require(str(path) in DEPENDENCY_SHA256 and file_sha(path) == DEPENDENCY_SHA256[str(path)],
            "qualification_dependency_changed:" + path.name)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_dependencies():
    require(DEPENDENCY_SHA256 and all(file_sha(path) == digest for path, digest in DEPENDENCY_SHA256.items()),
            "qualification_dependency_inventory_changed")


def consumer_module():
    return load_pinned(ROOT / "versions/v33_adaptive_evidence/scripts/audit_v33_secondary_provenance.py",
                       "_v36_private_secondary_consumer")


def private_tools(archive_sha256):
    require(archive_sha256 in ARCHIVE_SHA256.values() and re.fullmatch(r"[0-9a-f]{64}", archive_sha256 or ""),
            "qualifier_requires_exact_final_archive")
    value = load_pinned(ROOT / "versions/v36_component_quality/scripts/audit_v36_tool_reader.py", "_v36_private_tool_reader")
    # Only the version discriminator changes in this private module. All old
    # source pins, cache source proofs, recipes and admission rules remain.
    value.V32_ARCHIVE_SHA256 = archive_sha256
    return value


def remove_exact_errors(raw, proven, *, proof_passed, scope):
    """A positive helper permits only exact enumerated errors, never a flag."""
    out = copy.deepcopy(raw)
    errors = (out.get("integrity") or {}).get("errors")
    require(isinstance(errors, list), "missing_enumerated_integrity_errors")
    removed = []
    if proof_passed is True:
        remaining = []
        for error in errors:
            (removed if any(exact(error, value) for value in proven) else remaining).append(error)
        out["integrity"]["errors"] = remaining
        if removed:
            out["integrity"]["passed"] = not remaining
    out["raw_before_v36_exact_schema_supplement"] = copy.deepcopy(raw)
    out["v36_exact_schema_supplement"] = {"scope": scope, "removed_exact_errors": removed,
        "missing_source_or_repair_waived": False}
    return out


def secondary_fact_supplement(audit, proof):
    """Only the exact bound new namespace may resolve old scalar-source gaps."""
    out = copy.deepcopy(audit)
    raw = copy.deepcopy(out["research_audit"])
    removed, remaining = [], []
    safe = proof.get("secondary_fact_integrity", {}).get("passed") is True
    facts = {(row["call"], row["fact_id"]) for row in proof.get("secondary_fact_integrity", {}).get("proofs", [])}
    for error in raw.get("errors", []):
        supported = (safe and set(error) == {"reason", "call", "fact_id"}
            and error.get("reason") == "research_fact_source_mismatch"
            and ":secondary." in error.get("fact_id", "")
            and (error.get("call"), error.get("fact_id")) in facts)
        (removed if supported else remaining).append(copy.deepcopy(error))
    if removed:
        out["research_audit"].update(errors=remaining, passed=not remaining)
    out["checks"]["research_evidence_integrity"] = out["research_audit"].get("passed") is True and safe
    out["checks"]["delivered_secondary_fact_integrity"] = safe
    out["v36_secondary_fact_audit"] = {"raw_research_audit": raw, "consumer": proof,
        "removed_exact_errors": removed, "historical_verdict_modified": False}
    return out


def response_contract_audit(events, planner):
    """Successful events must satisfy the shipped complete-document decoder.

    Failed transport/schema responses are retained failures, not qualified
    proposals. There is no prose-prefix or nested-wrapper rescue here.
    """
    errors, checked = [], []
    for event in events:
        if event.get("event") != "response" or event.get("status") != "ok":
            continue
        try:
            parsed = planner._extract_json(event.get("response"))
            require(planner._response_schema(event.get("purpose"), parsed), "successful_event_violates_response_schema")
            checked.append({"call": event.get("call"), "request_sha256": event.get("request_sha256"),
                "response_sha256": hashlib.sha256(event["response"].encode()).hexdigest()})
        except (ValueError, TypeError, AttributeError, KeyError) as exc:
            errors.append({"call": event.get("call"), "reason": str(exc)})
    return {"passed": not errors, "errors": errors, "verified": checked}


def selected_ancestry_audit(trials, publication):
    errors, indexed, visited, active = [], {}, set(), set()
    for index, row in enumerate(trials):
        identity = row.get("trial_id")
        if not isinstance(identity, str) or not identity or identity in indexed:
            errors.append({"reason": "duplicate_or_invalid_primary_id", "trial_id": identity})
        else:
            indexed[identity] = (index, row)
    def visit(identity):
        if identity in active:
            errors.append({"reason": "selected_ancestry_cycle", "trial_id": identity}); return
        if identity in visited:
            return
        if identity not in indexed:
            errors.append({"reason": "selected_ancestor_missing", "trial_id": identity}); return
        visited.add(identity); active.add(identity)
        position, row = indexed[identity]
        candidate = row.get("candidate") or {}
        parents = [candidate.get("parent_id"), *candidate.get("reference_ids", [])]
        parents += [m.get("trial_id") for m in (candidate.get("ensemble") or {}).get("members", [])]
        for parent in parents:
            if parent is None:
                continue
            if not isinstance(parent, str) or not parent:
                errors.append({"reason": "selected_ancestor_identity_invalid", "trial_id": identity}); continue
            if parent in indexed and indexed[parent][0] >= position:
                errors.append({"reason": "selected_ancestor_not_prior", "trial_id": identity, "parent_id": parent})
            visit(parent)
        active.remove(identity)
    members = publication.get("members") or []
    if len(members) != 1 or type(members[0].get("weight")) not in (int, float) or members[0]["weight"] != 1.:
        errors.append({"reason": "publication_is_not_one_measured_atomic_recipe"})
    for member in members:
        identity = member.get("trial_id"); visit(identity)
        row = indexed.get(identity, (None, {}))[1]
        if not (row.get("status") == "ok" and row.get("purpose", "primary_search") == "primary_search"
                and row.get("worker_started") is True and row.get("training_completed") is True):
            errors.append({"reason": "selected_recipe_not_trained_primary", "trial_id": identity})
    return {"passed": not errors, "errors": errors, "verified_ancestor_ids": sorted(visited)}


def repair_provenance_audit(trials, events, tools, archive_sha256, llm_audit):
    """Fresh repair evidence is mandatory even when the old recipe was valid."""
    errors, proofs, accepted_repairs = [], [], []
    _, modern, _ = tools._readers(archive_sha256)
    legacy = tools.compact_payload_module(ROOT / ".local_setup/v21_audit_compat/legacy_adapter.py",
                                           archive_sha256=archive_sha256)
    indexed = {row.get("trial_id"): row for row in trials}
    for event in events:
        if event.get("event") != "repair_proposal" or event.get("candidate") is None:
            continue
        candidate = event["candidate"]
        try:
            require(isinstance(candidate, dict), "invalid_repair_candidate")
            failed = indexed.get(event.get("failed_trial_id"), {})
            require(failed.get("status") not in (None, "ok", "pending", "running")
                    and failed.get("error"), "missing_exact_repair_failure")
            receipt = candidate.get("evidence_audit")
            require(isinstance(receipt, dict) and receipt.get("passed") is True, "missing_fresh_repair_audit")
            parsed, wire, facts = modern._wire(receipt, events)
            request = modern._one(events, lambda row: row.get("event") == "request"
                and row.get("call") == wire["call"] and row.get("request_sha256") == wire["request_sha256"])
            require(request.get("purpose") == "repair", "repair_reused_nonrepair_call")
            raw = parsed.get("candidate", parsed) if isinstance(parsed, dict) else None
            require(isinstance(raw, dict) and modern._intent_matches(raw, candidate, indexed)
                    and modern._claims(candidate, facts), "repair_intent_or_claims_changed")
            require(legacy.verified_bounded_failure(failed, request, events).get("passed") is True,
                    "repair_failed_source_not_delivered_exactly")
            proofs.append({"failed_trial_id": event["failed_trial_id"], **wire})
            accepted_repairs.append((event, wire))
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            errors.append({"reason": str(exc), "failed_trial_id": event.get("failed_trial_id")})
    # A missing acceptance event is not evidence of a fresh repair. Replay the
    # inverse link as well: each physically trained repair candidate must have
    # exactly one accepted candidate backed by the failed execution proof above.
    for row in trials:
        candidate = row.get("candidate") or {}
        receipt = candidate.get("evidence_audit") or {}
        if not (row.get("status") == "ok" and row.get("training_completed") is True
                and row.get("origin", candidate.get("origin")) == "llm" and isinstance(receipt, dict)):
            continue
        matching_requests = [event for event in events if event.get("event") == "request"
            and event.get("call") == receipt.get("call")
            and event.get("request_sha256") == receipt.get("request_sha256")]
        if not any(event.get("purpose") == "repair" for event in matching_requests):
            continue
        accepted = [(event, wire) for event, wire in accepted_repairs
            if wire.get("call") == receipt.get("call") and wire.get("request_sha256") == receipt.get("request_sha256")
            and modern._intent_matches(event["candidate"], candidate, indexed)]
        if len(matching_requests) != 1 or len(accepted) != 1:
            errors.append({"reason": "trained_repair_missing_unique_accepted_failure_proof",
                "trial_id": row.get("trial_id"), "call": receipt.get("call")})
    # The full ordinary citation replay must also pass; an absent repair event
    # cannot launder a trained repaired recipe with absent/stale citations.
    replay = llm_audit.get("trained_claim_replay")
    if not isinstance(replay, list) or any(row.get("passed") is not True for row in replay):
        errors.append({"reason": "trained_candidate_request_provenance_failed"})
    return {"passed": not errors, "errors": errors, "verified_repairs": proofs,
        "repair_count": len(proofs), "missing_provenance_reconstructed": False}


def synchronous_audit(work, report, config, arm):
    path = Path(work) / "sequential_search.json"
    summary = json.loads(path.read_text()) if path.is_file() else {}
    expected = {"architecture": ARCHITECTURES[arm], "execution": "sync", "concurrent_planning": False}
    checks = {"effective_sync": config.get("llm_execution") == "sync",
        "report_architecture": report.get("architecture") == ARCHITECTURES[arm],
        "harness_disabled": report.get("harness") == {"execution": "sync", "enabled": False},
        "controller_completed": all(summary.get(k) == v for k, v in expected.items()) and bool(summary.get("stop_reason")),
        "report_controller_identity": all((report.get("sequential_search") or {}).get(k) == summary.get(k)
            for k in (*expected, "stop_reason", "phase_counts")),
        "no_async_artifacts": not any((Path(work) / name).exists() for name in ("harness_events.jsonl", "harness_state.json"))}
    return {"passed": all(checks.values()), "checks": checks, "summary": summary}


def project_plan(plan, job):
    out = copy.deepcopy(plan)
    identity = f"s{job['seed']}/{job['arm']}/{job['case']}"
    out["archives"] = {"v26": copy.deepcopy(plan["archives"][job["arm"]])}
    out["contracts"] = {"v26": {job["case"]: copy.deepcopy(plan["contracts"][identity])}}
    out["settings"]["seed"] = job["seed"]
    return out


def compact_base_evidence(directory, job, plan, old, private_base, tools):
    projected = project_plan(plan, job)
    projected_job = {**job, "arm": "v26"}
    raw = old.agent_evidence(directory, projected_job, projected, private_base)
    original = private_base.evidence
    try:
        private_base.evidence = tools.compact_payload_module(original,
            archive_sha256=plan["archives"][job["arm"]]["sha256"])
        audit = old.agent_evidence(directory, projected_job, projected, private_base)
    finally:
        private_base.evidence = original
    audit["raw_before_v36_compact_wire_replay"] = raw
    return audit


def audit_tool_metadata(work, archive, archive_sha256):
    """Full inherited tool checks plus exact automatic-recipe origin proof.

    This seam is deliberately not a full live qualification callback. It lets
    saved controlled functional records test all new adapters without fitting.
    """
    tools = private_tools(archive_sha256)
    ensemble = load_pinned(HERE / "audit_v27_ensembles.py", "_v36_raw_ensemble_reader")
    raw = ensemble.audit_run(work)
    full = tools.audit_ensembles(work, archive_sha256=archive_sha256, raw_audit=raw)
    modern = tools.audit_run(work, archive_sha256=archive_sha256)
    atomic_module = load_pinned(HERE / "audit_v36_atomic_ensemble.py", "_v36_atomic_builtin_reader")
    atomic = atomic_module.audit(work, Path(archive), archive_sha256)
    passed = atomic.get("integrity", {}).get("passed") is True
    full = remove_exact_errors(full, atomic.get("resolved_legacy_errors", []), proof_passed=passed,
        scope="source-bound builtin atomic recipes only; no live action inferred")
    modern = remove_exact_errors(modern, atomic.get("resolved_modern_errors", []), proof_passed=passed,
        scope="source-bound builtin atomic recipes only; no live action inferred")
    if passed:
        # Failure-feedback proof still needs a separately source-bound atomic
        # identity. Do not infer LLM origin or successful training from this list.
        full["verified_atomic_trial_ids"] = sorted(set(full.get("verified_atomic_trial_ids", []))
            | set(atomic.get("verified_primary_ids", [])) | set(atomic.get("verified_physical_ids", [])))
    return full, modern, atomic


def component_publication_audit(work, publication, *, primary_split_hash, strict_json):
    """Affirmative selected-worker/refit proof in addition to every old check.

    Read only saved JSON metadata. No prediction, label, estimator, source
    execution or model fit is needed. This check cannot resolve any old FAIL.
    """
    errors, verified = [], []
    root = Path(work).resolve()
    members = publication.get("members")
    def capacity_failed(value):
        if isinstance(value, dict):
            return (value.get("cooperative_deadline_reached") is True
                or value.get("fit_capacity_complete") is False
                or value.get("stop_reason") in {"deadline", "timeout", "time_budget_exhausted"}
                or any(capacity_failed(item) for item in value.values()))
        return isinstance(value, list) and any(capacity_failed(item) for item in value)
    try:
        require(isinstance(members, list) and 1 <= len(members) <= 5,
            "component_publication_missing_members")
        require(isinstance(primary_split_hash, str) and bool(primary_split_hash)
            and primary_split_hash != "full_training", "component_primary_split_unbound")
        identities, weights = set(), []
        for member in members:
            require(isinstance(member, dict), "component_member_not_object")
            identity, weight = member.get("trial_id"), member.get("weight")
            require(isinstance(identity, str) and re.fullmatch(r"t\d{3,}_[0-9a-f]{8}", identity)
                and identity not in identities, "component_member_identity_invalid")
            require(type(weight) in (float, int) and math.isfinite(weight) and weight > 0,
                "component_member_weight_invalid")
            identities.add(identity); weights.append(weight)
        require(abs(math.fsum(weights) - 1.) <= 1e-7, "component_weights_do_not_sum_to_one")
        full = publication.get("source") == "full_data_refit"
        require(publication.get("trained_prediction") is True
            and publication.get("source") in {"full_data_refit", "selected_validation_models"}
            and publication.get("full_refit_complete") is full,
            "component_publication_source_inconsistent")
        require(type(publication.get("refits_successful")) is int
            and publication["refits_successful"] == (len(members) if full else 0),
            "component_refit_count_inconsistent")
    except (ValueError, TypeError, AttributeError, OverflowError) as exc:
        return {"passed": False, "errors": [{"reason": str(exc)}], "verified": [],
            "historical_failures_waived": False}
    for member in members:
        identity = member["trial_id"]
        try:
            require(type(member.get("full_data_refit")) is bool
                and member["full_data_refit"] is full, "component_member_scope_inconsistent")
            fit_id = "refit_" + identity if full else identity
            path = (root / ("refits" if full else "trials") / fit_id / "evidence.json").resolve()
            require(path.is_relative_to(root) and path.is_file(), "component_selected_evidence_missing")
            require(file_sha(path) == member.get("fit_evidence_sha256"), "component_selected_evidence_hash_changed")
            row = strict_json(path.read_text())
            require(isinstance(row, dict) and row.get("trial_id") == fit_id and row.get("status") == "ok",
                "component_selected_execution_identity_invalid")
            require(all(row.get(key) is True for key in
                ("worker_started", "training_started", "training_completed")), "component_worker_training_flags_missing")
            execution = row.get("execution")
            require(isinstance(execution, dict) and execution.get("status") == "ok"
                and type(execution.get("returncode")) is int and execution["returncode"] == 0,
                "component_worker_execution_not_successful")
            require(row.get("purpose") == ("full_refit" if full else "primary_search")
                and row.get("split_hash") == ("full_training" if full else primary_split_hash),
                "component_selected_split_or_purpose_changed")
            metadata = row.get("metadata", {})
            require(isinstance(metadata, dict), "component_metadata_not_object")
            isolation = row.get("worker_isolation")
            require(isinstance(isolation, dict) and all(isolation.get(key) is True for key in
                ("sandboxed", "filesystem_isolated", "network_isolated")), "component_worker_isolation_unverified")
            for source in (row, metadata):
                validity = source.get("validity")
                require(not isinstance(validity, dict) or validity.get("valid") is not False,
                    "component_explicit_invalid_execution")
                require(not any(source.get(key) is True for key in ("data_leakage_detected", "target_leakage_detected",
                    "confirmation_labels_used_for_fit", "primary_validation_labels_used_for_fit", "outer_labels_used_for_fit")),
                    "component_explicit_fit_label_leakage")
                for key in ("isolation", "worker_isolation", "feature_isolation"):
                    scope = source.get(key)
                    if isinstance(scope, dict):
                        require(not any(scope.get(flag) is False for flag in
                            ("sandboxed", "filesystem_isolated", "network_isolated", "filesystem_denied", "network_denied")),
                            "component_explicit_invalid_" + key)
                        require(key != "feature_isolation" or scope.get("input_contains_labels") is not True,
                            "component_generated_features_received_labels")
            if full:
                completion = row.get("refit_completion")
                require(isinstance(completion, dict) and all(completion.get(key) is True for key in
                    ("complete", "full_training_rows", "fit_capacity_complete"))
                    and completion.get("cooperative_deadline_reached") is False
                    and not capacity_failed(metadata), "component_full_refit_not_complete")
            verified.append({"trial_id": identity, "fit_trial_id": fit_id, "full_data_refit": full,
                "evidence_sha256": file_sha(path)})
        except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
            errors.append({"trial_id": identity, "reason": str(exc)})
    return {"passed": not errors, "errors": errors, "verified": verified,
        "historical_failures_waived": False,
        "scope": "Exact selected saved worker execution, split, isolation and complete-refit metadata; no quality claim."}


def finalize_checks(audit, *, publication, wire, treatment, ancestry, repair, sequential,
                    response_contract, config_match, split_match, secondary_budget, component_publication):
    checks = copy.deepcopy(audit.get("checks", {}))
    # V26 had asynchronous execution; the synchronous successor supplies its
    # own affirmative controller proof. Every other unresolved legacy FAIL stays.
    checks.pop("asynchronous_execution", None)
    checks.update(split_exact_constructor=bool(split_match), effective_config_exact_job=bool(config_match),
        trained_publication_provenance=publication.get("passed") is True,
        prediction_contract=(publication.get("passed") is True and checks.get("submission_verified") is True
                             and checks.get("runtime_prediction_hash") is True),
        exact_live_provider_wire=wire.get("passed") is True,
        llm_proposal_training_feedback=treatment.get("passed") is True,
        repair_provenance=repair.get("passed") is True,
        selected_ancestry_integrity=ancestry.get("passed") is True,
        confirmation_refit_integrity=(publication.get("passed") is True
            and audit.get("v36_tools_audit", {}).get("whole_recipe_admission", {}).get("integrity", {}).get("passed") is True),
        synchronous_sequential_execution=sequential.get("passed") is True,
        successful_response_contract=response_contract.get("passed") is True,
        exact_secondary_budget=secondary_budget.get("passed") is True,
        component_publication_integrity=component_publication.get("passed") is True)
    for name in REQUIRED_CHECKS:
        checks.setdefault(name, False)
    require(all(type(value) is bool for value in checks.values()), "nonboolean_full_audit_check")
    return checks


def audit_attempt(directory, job, plan, *, base):
    """Runner callback; no scorer, prediction-value read, model or network call."""
    verify_dependencies()
    directory = Path(directory).resolve()
    arm, seed, case = job["arm"], job["seed"], job["case"]
    require(arm in ARCHIVE_SHA256 and type(seed) is int and seed >= 0, "unknown_attempt_identity")
    archive = plan["archives"][arm]
    digest = ARCHIVE_SHA256[arm]
    require(re.fullmatch(r"[a-f0-9]{64}", digest or "") and archive["sha256"] == digest
            and file_sha(archive["path"]) == digest, "qualification_archive_binding_failed")
    identity = f"s{seed}/{arm}/{case}"
    require(job.get("attempt_id", identity) == identity, "attempt_coordinate_mismatch")
    contract_ref = plan["contracts"][identity]
    require(file_sha(contract_ref["path"]) == contract_ref["sha256"], "constructor_receipt_changed")
    consumer = consumer_module()
    source_inventory = source_inventory_audit(directory / "task", archive)
    contract = consumer.strict_json(Path(contract_ref["path"]).read_text())
    common = contract["common_split"]
    require(file_sha(common["path"]) == common["sha256"], "constructor_split_changed")
    require(contract["effective_config"].get("seed") == seed
            and consumer.strict_json(Path(common["path"]).read_text()).get("seed") == seed,
            "constructor_seed_not_requested_job")
    # Clone all helper modules so changing the per-job seed or compact-reader
    # seam cannot affect another attempt or any historical module instance.
    old = load_pinned(HERE / "run_v26_comparison.py", "_v36_private_full_base")
    old.SETTINGS = {**copy.deepcopy(plan["settings"]), "seed": seed}
    _, private_base = old.helpers()
    require(Path(base.__file__).resolve() == Path(private_base.__file__).resolve(), "unexpected_runner_base")
    private_base.SEED = seed
    tools = private_tools(digest)
    audit = compact_base_evidence(directory, job, plan, old, private_base, tools)
    work = private_base.safe_work(audit["report"], directory / "task")
    def read(name, fallback=None):
        path = work / name
        if not path.exists():
            return fallback
        text = path.read_text(encoding="utf-8")
        return ([consumer.strict_json(line) for line in text.splitlines() if line.strip()]
                if path.suffix == ".jsonl" else consumer.strict_json(text))
    trials, events, results = read("trials.json", []), read("llm_events.jsonl", []), read("research_results.json", [])
    fits = [consumer.strict_json(path.read_text()) for path in sorted(work.glob("research_fits/*/evidence.json"))]
    config, publication = read("config.json", {}), read("submission_state.json", {})
    strict_report = consumer.strict_json((directory / "task/frankenml_report.json").read_text())
    require(exact(strict_report, read("report.json", {})) and exact(strict_report, audit["report"]),
            "task_and_work_report_differ")
    audit["checks"]["source_exact_archive"] = (audit["checks"].get("source_exact_archive") is True
                                                 and source_inventory["passed"])
    before_hashes = {str(path): file_sha(path) for path in work.rglob("*")
        if path.is_file() and path.suffix in {".json", ".jsonl"}}
    ensemble = load_pinned(HERE / "audit_v27_ensembles.py", "_v36_raw_ensemble_reader")
    audited_ensemble, tool_audit, atomic = audit_tool_metadata(work, archive["path"], digest)
    atomic_passed = atomic.get("integrity", {}).get("passed") is True
    audit = ensemble.supplement_frozen_audit(audit, audited_ensemble)
    audit["ensemble_audit"] = audited_ensemble
    audit["checks"]["ensemble_evidence_integrity"] = audited_ensemble["integrity"]["passed"] is True and atomic_passed
    audit["checks"]["atomic_builtin_evidence_integrity"] = atomic_passed
    audit["v36_atomic_builtin_audit"] = atomic
    runner = load_pinned(HERE / "run_v32_comparison.py", "_v36_pinned_full_runner")
    audit = runner.compact_bounded_evidence(audit, work, tools, digest)
    audit["v36_tools_audit"] = tool_audit
    audit["checks"]["tool_trace_integrity"] = tool_audit["integrity"]["passed"] is True
    audit = tools.supplement_research_audit(audit, work, archive_sha256=digest)
    reader = consumer.pinned_reader(HERE / "v19_benchmark_adapter.py")
    with consumer.archive_modules(archive["path"], digest) as (memory, planner):
        secondary = consumer.audit_records(trials, events, results, fits, reader=reader, memory=memory, planner=planner)
        audit = secondary_fact_supplement(audit, secondary)
        response_contract = response_contract_audit(events, planner)
    wire = runner.live_wire_audit(events, audit["activity"]["llm_usage"], plan["provider"]["model"])
    treatment = old.treatment_audit(trials, events, audit["llm_audit"])
    treatment["gates"]["exact_live_provider_wire"] = wire["passed"]
    treatment["gates"]["successful_response_contract"] = response_contract["passed"]
    treatment["passed"] = all(treatment["gates"].values())
    ancestry = selected_ancestry_audit(trials, publication)
    repair = repair_provenance_audit(trials, events, tools, digest, audit["llm_audit"])
    sequential = synchronous_audit(work, audit["report"], config, arm)
    budget = audit["report"].get("secondary_fit_budget", {})
    secondary_budget = {"passed": (type(budget.get("actual")) is int and budget["actual"] == len(fits)
        and budget.get("limit") == plan["settings"]["secondary_fits"]
        and 0 <= budget["actual"] <= budget["limit"]
        and len({row.get("trial_id") for row in fits}) == len(fits)
        and budget.get("cache_hits") == sum(row.get("reused_model_fits", 0) for row in results)),
        "reported": budget, "physical_fit_records": len(fits),
        "cache_quality_proofs": "Pinned V32 full pair/source/original-use reader; counters alone cannot admit a model"}
    expected_config = {"seed": seed, "seconds": plan["settings"]["seconds"], "threads": plan["settings"]["threads"],
        "memory_mb": plan["settings"]["memory_mb"], "llm": True, "llm_features": True,
        "llm_execution": "sync", "budget_mode": "time"}
    config_match = exact(config, contract["effective_config"]) and all(exact(config.get(k), v) for k, v in expected_config.items())
    split_match = (audit["split"].get("same_common_partitions") is True
        and audit["split"].get("report_hash_matches_arrays") is True
        and audit["split"].get("actual_partition_hash") == common["engine_split_hash"])
    component_publication = component_publication_audit(work, publication,
        primary_split_hash=common["engine_split_hash"], strict_json=consumer.strict_json)
    checks = finalize_checks(audit, publication=audit["publication_audit"], wire=wire, treatment=treatment,
        ancestry=ancestry, repair=repair, sequential=sequential, response_contract=response_contract,
        config_match=config_match, split_match=split_match, secondary_budget=secondary_budget,
        component_publication=component_publication)
    checks["read_only_evidence_stable"] = all(file_sha(path) == value for path, value in before_hashes.items())
    essential = ("report_exists", "runtime_exists", "source_exact_archive", "input_exact_manifest",
        "submission_verified", "runtime_prediction_hash", "prediction_contract", "trained_publication_provenance",
        "component_publication_integrity")
    audit.update(full_run_qualification_performed=True,
        binding={"attempt_id": identity, "seed": seed, "archive_sha256": digest, "constructor_sha256": contract_ref["sha256"]},
        checks=checks, passed=all(checks.values()), diagnostic_scoring_allowed=all(checks.get(k) is True for k in essential),
        actual_llm_treatment=treatment, live_provider_wire_audit=wire, response_contract_audit=response_contract,
        selected_ancestry_audit=ancestry, repair_provenance_audit=repair, sequential_audit=sequential,
        secondary_budget_audit=secondary_budget, component_publication_audit=component_publication,
        source_metadata_sha256=before_hashes,
        source_inventory_audit=source_inventory,
        qualifier_source_sha256=file_sha(__file__), qualification_dependency_sha256=copy.deepcopy(DEPENDENCY_SHA256),
        limitations=["Worker/source/receipt consistency is independently replayed without fitting or opening prediction values.",
            "Private confirmation-label arithmetic is not rerun; exact saved guard/admission/publication identities are checked.",
            "No live request, trained model, feedback cycle or selected contribution follows from tool availability.",
            "All raw historical audit failures remain nested; no historical result is requalified."])
    audit["activity"].update(actual_llm_treatment=treatment, trained_llm_treatment_received=treatment["passed"],
        tool_audit=tool_audit, ensemble_audit=audited_ensemble)
    return audit
