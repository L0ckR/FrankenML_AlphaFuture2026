"""Exact-release JSON metadata proof for automatic fixed whole blends.

This is an additional schema proof, never a replacement for live-LLM, repair,
research or final submission audits. It emits only exact legacy error objects
whose missing LLM-origin requirement is inapplicable to a proven builtin recipe.
No labels, predictions, model code, estimators, network or fits are opened.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import re
import zipfile

try:
    from . import audit_v30_tools as old
except ImportError:
    import audit_v30_tools as old

V32_AUDITOR_SHA256 = "2f1655c3994672a0ba90d2bef6a8e1b203ee40644f21506792ddd727405168b2"
V30_AUDITOR_SHA256 = "7102f503cf8ed5ab6b8afb27ad9e7ea8f2975beb2d1c44b28b0daf9d7b1b87aa"
V33_ARCHIVE_SHA256 = "fe4b910a609af90038b2b9dd16d8c15c1e22bae65524e9fc833a634fb5e01ea0"
# Add a prospectively reviewed exact candidate SHA before freezing its protocol.
V34_ARCHIVE_SHA256 = "cd4c0836581da71ef28a0cc4fe13ba7b09c740ba5415b11adb49057886c0ed1a"
ALLOWED_ARCHIVES = {V33_ARCHIVE_SHA256, V34_ARCHIVE_SHA256}
ATOMIC_SOURCE_SHA256 = {
    "frankenml_engine.py": "2c5f95f29aac9c3d050c0f379250f232436d92a6caa21dda04ae0cee94c51de1",
    "frankenml_ensemble_tools.py": "2178600fda8f239f34822225c62b8696e03d3931e0520fe21d0344954c0a686c",
    "frankenml_ensemble.py": "c55024b0d290c6f6573cdc66f1b6dfa3cca5bb8a113001fe717feb9d909e3b04",
    "frankenml_decisions.py": "5983dd7aed2d248e4f6f917444a7987c0423aa2273d56546125de19ccec274ed",
    "frankenml_confirmation.py": "629bd34364f7f24241c7349bd278aed9fab0b95c496579c496d5adb2e3a72c61",
    "frankenml_sequential_validation.py": "e5a7e38c78a4c470f4a7791fcf39bf790a904e7c6399c0189230efb32c68bbb2",
    "frankenml_special_models.py": "425ebadb3fa8f646b7fdf1c3e75d0334eeedf6bf66c024c715601f35c07ce19e",
    "frankenml_submission_state.py": "b8aa54ea84ba06b555f719dde5616509fab88ef127bee1f6f9cf3dbbcb69090e",
    "frankenml_secondary_budget.py": "b073e84f43d9e29f683d86b6ba25dfe86c6ab86ff5530d541457fbe70db89356",
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def same(a, b):
    return digest(a) == digest(b)


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate_json_key")
        result[key] = value
    return result


def _finite_tree(value):
    if isinstance(value, dict):
        for item in value.values(): _finite_tree(item)
    elif isinstance(value, list):
        for item in value: _finite_tree(item)
    elif isinstance(value, float):
        require(math.isfinite(value), "nonfinite_json_number")


class Evidence:
    def __init__(self, work):
        self.root = Path(work).resolve()
        self.hashes, self.errors = {}, []

    def read(self, relative, default):
        path = (self.root / relative).resolve()
        require(path.is_relative_to(self.root) and path.suffix in {".json", ".jsonl"}, "unsafe_metadata_path")
        require(path.is_file(), "missing_metadata:" + relative)
        raw = path.read_bytes(); self.hashes[relative] = hashlib.sha256(raw).hexdigest()
        def load(text):
            value = json.loads(text, object_pairs_hook=_pairs,
                parse_constant=lambda value: (_ for _ in ()).throw(ValueError("nonfinite_json_constant")))
            _finite_tree(value)
            return value
        value = [load(line) for line in raw.decode().splitlines() if line.strip()] if path.suffix == ".jsonl" else load(raw)
        require(type(value) is type(default), "unexpected_metadata_type:" + relative)
        return value


def _identity(value):
    require(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_\-]+", value), "unsafe_trial_identity")
    return value


def _archive(path, expected):
    require(expected in ALLOWED_ARCHIVES and file_sha(path) == expected, "unreviewed_or_changed_archive")
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        require(names and len(names) == len(set(names)) and all(Path(n).name == n and n.endswith(".py") for n in names),
            "archive_not_flat_unique_python")
        inventory = {n: hashlib.sha256(archive.read(n)).hexdigest() for n in names}
    require(all(inventory.get(n) == v for n, v in ATOMIC_SOURCE_SHA256.items()), "atomic_implementation_changed")
    return inventory


def _readers():
    require(file_sha(old.__file__) == V30_AUDITOR_SHA256, "pinned_v30_auditor_changed")
    v32 = old._private(Path(__file__).with_name("audit_v32_tools.py"), V32_AUDITOR_SHA256, "_v34_atomic_v32")
    base, modern, legacy = v32._readers(v32.V32_ARCHIVE_SHA256)
    v32._install_cache_pair_reader(base)
    return base, modern, legacy, v32


def _index(rows):
    result = {}
    for row in rows:
        identity = _identity(row.get("trial_id"))
        require(identity not in result, "duplicate_trial_identity")
        result[identity] = row
    return result


def _capacity(value):
    if isinstance(value, dict):
        return (value.get("cooperative_deadline_reached") is True or value.get("fit_capacity_complete") is False
            or value.get("stop_reason") in {"deadline", "timeout", "time_budget_exhausted"}
            or any(_capacity(child) for child in value.values()))
    return isinstance(value, list) and any(_capacity(child) for child in value)


def _complete(row):
    execution = row.get("execution", {})
    return (row.get("status") == "ok" and row.get("training_started") is True
        and row.get("training_completed") is True and row.get("worker_started") is True
        and execution.get("status") == "ok" and type(execution.get("returncode")) is int
        and execution["returncode"] == 0 and not _capacity(row.get("metadata", {})))


def _physical(source, row, relative, base, inventory, packages, *, complete=True):
    """Bind manifest row to its unchanged actual worker evidence and request."""
    saved = source.read(relative + "/evidence.json", {})
    require(same(saved, row), "physical_evidence_differs_from_manifest")
    request = source.read(relative + "/request.json", {})
    execution = source.read(relative + "/execution.json", {})
    require(same(request.get("candidate"), row.get("candidate")), "physical_request_recipe_changed")
    require(same(execution, row.get("execution")), "physical_execution_changed")
    base._validity(row)
    settings = row.get("execution_settings", {})
    require(all(type(settings.get(k)) is int and settings[k] >= low for k, low in (("seed", 0), ("threads", 1), ("memory_mb", 1)))
        and finite(settings.get("time_cap_seconds")) and settings["time_cap_seconds"] > 0, "invalid_physical_resources")
    require(request.get("seed") == settings["seed"] and request.get("threads") == settings["threads"]
        and request.get("max_seconds") == settings["time_cap_seconds"], "physical_request_resources_changed")
    package = Path(request.get("package_root", "")).resolve()
    if str(package) not in packages:
        require(package.is_dir() and {p.name:file_sha(p) for p in package.glob("*.py")} == inventory,
            "executed_source_inventory_differs_from_archive")
        packages[str(package)] = digest(inventory)
    if complete:
        worker = source.read(relative + "/result.json", {})
        require(same(worker.get("metadata"), row.get("metadata")) and all(worker.get(k) == row.get(k)
            for k in ("best_iteration", "actual_training_rows", "actual_training_target_rows", "actual_validation_rows", "actual_test_rows")),
            "worker_result_metadata_changed")
        require(_complete(row), "incomplete_physical_fit")
        isolation = row.get("worker_isolation", {})
        require(all(isolation.get(k) is True for k in ("sandboxed", "filesystem_isolated", "network_isolated")),
            "physical_isolation_unverified")
    else:
        if (source.root / relative / "result.json").is_file():
            worker = source.read(relative + "/result.json", {})
            base._validity({"metadata":worker.get("metadata",{})})
        require(not _complete(row) and row.get("purpose") != "full_refit",
            "diagnostic_route_cannot_hide_complete_or_failed_selected_refit")
        require(row.get("status") in {"ok", "error", "timeout", "failed", "capacity_limited"}
            and (row.get("status") != "ok" or _capacity(row.get("metadata", {}))
                or row.get("training_completed") is False), "unexplained_incomplete_fit")
        require(row.get("metadata", {}).get("partial_publication_allowed") is not True,
            "partial_atomic_publication_allowed")
    return {"trial_id": row["trial_id"], "evidence_sha256": source.hashes[relative + "/evidence.json"],
        "canonical_record_sha256": digest(row), "request_sha256": source.hashes[relative + "/request.json"],
        "purpose": row.get("purpose", "primary_search"), "complete": complete}


def _candidate(primary, proposal, trials, state, legacy, base):
    candidate = primary["candidate"]; spec = candidate.get("ensemble", {})
    require(primary.get("origin") == candidate.get("origin") == "builtin", "automatic_origin_mismatch")
    require(candidate.get("family") == "llm_ensemble" and candidate.get("changed_component") == "ensemble_composition"
        and candidate.get("params") == {} and candidate.get("features") == {}
        and candidate.get("target_transform") == "none" and candidate.get("class_weight_power") == 0,
        "unexpected_automatic_recipe_schema")
    require(not any(candidate.get(k) for k in ("evidence_audit", "evidence_claims", "proposal_provenance", "feature_code", "feature_request")),
        "automatic_recipe_fabricates_llm_or_code_provenance")
    require(spec.get("method") == "blend" and spec.get("weight_mode", "fixed") == "fixed"
        and not set(spec) - {"method", "weight_mode", "members", "weights"}, "automatic_recipe_is_not_fixed_blend")
    ids = [_identity(m.get("trial_id")) for m in spec.get("members", [])]
    weights = spec.get("weights")
    require(2 <= len(ids) <= 5 and len(set(ids)) == len(ids) and isinstance(weights, list)
        and len(weights) == len(ids) and all(finite(w) and w > 0 for w in weights)
        and math.isclose(sum(weights), 1., rel_tol=0., abs_tol=1e-12), "invalid_fixed_members_or_weights")
    require([candidate.get("parent_id"), *candidate.get("reference_ids", [])] == ids, "atomic_ancestry_mismatch")
    require(proposal.get("trial_id") == primary["trial_id"] and same(proposal.get("candidate"), candidate)
        and proposal.get("recipe_fingerprint") == primary.get("semantic_fingerprint")
        and proposal.get("weights_locked_before_secondary") is True
        and proposal.get("confirmation_labels_used") is False and proposal.get("publication_authorized") is False
        and proposal.get("initiator") == "automatic_primary_weight_search", "automatic_proposal_not_exact_prelocked_recipe")
    require(proposal.get("primary_time_cap_seconds") == primary.get("execution_settings", {}).get("time_cap_seconds"),
        "primary_cap_differs_from_prelocked_plan")
    members = base._components(primary, trials, state, legacy)
    require(all(trials[i].get("split_hash") == primary.get("split_hash") for i in ids), "member_primary_split_changed")
    return members


def _pair_proofs(source, primary, state, results, base, legacy, inventory, packages):
    context = state.get("admission_context", {}); anchor_id = context.get("anchor_trial_id")
    trials = _index(source.read("trials.json", [])); anchor = trials.get(anchor_id, {})
    hashes = context.get("split_hashes", []); metric = state.get("task_context", {}).get("metric")
    require(isinstance(hashes, list) and 1 <= len(hashes) <= 5 and len(set(hashes)) == len(hashes), "invalid_canonical_split_inventory")
    policy = context.get("validation_policy", {})
    require(set(policy) == {"minimum_mean_gain", "minimum_mean_gain_relative", "max_fold_deterioration", "max_fold_deterioration_relative"}
        and all(type(v) in (float, int) and v == 0 for v in policy.values()), "admission_margins_changed")
    proofs, physical = [], []
    matching = [r for r in results if r.get("tool") == "validate_recipe_pair" and r.get("action", {}).get("trial_id") == primary["trial_id"]]
    for result in matching:
        fully_complete = result.get("status") == "ok" and result.get("budget_stopped_before_fold") is None
        for side in ("candidate", "baseline"):
            rows = result.get("evaluations", {}).get(side, [])
            fully_complete &= len(rows) == len(hashes)
            for row in rows:
                fit_id = _identity(row.get("fit_trial_id")); relative = "research_fits/" + fit_id
                if not (source.root / relative / "evidence.json").is_file():
                    require(row.get("status") == "unavailable" and not row.get("source_record_sha256"),
                        "missing_started_secondary_source")
                    fully_complete = False
                    continue
                fit = source.read(relative + "/evidence.json", {})
                done = _complete(fit)
                require(row.get("source_record_sha256") == digest(fit)
                    and (row.get("completion_evidence") or {}).get("complete") is done,
                    "secondary_original_source_or_completion_changed")
                expected_status = fit.get("status") if done or fit.get("status") != "ok" else "capacity_limited"
                require(row.get("status") == expected_status, "secondary_status_changed")
                fully_complete &= done
                proof = _physical(source, fit, relative, base, inventory, packages, complete=done)
                if fit.get("candidate", {}).get("family") == "llm_ensemble":
                    require(same(fit["candidate"], primary["candidate"])
                        and same(fit.get("effective_config"), primary.get("effective_config")), "secondary_whole_recipe_changed")
                    if done: legacy._training(fit)
                    physical.append(proof)
        if fully_complete:
            proofs.append(base._pair(result, primary, anchor, hashes, metric, source))
    return proofs, physical


def _selected(source, primary, state, proofs, refits, base, legacy, inventory, packages):
    selection = source.read("selection.json", {}); locked = source.read("locked_supervised_comparison.json", {})
    publication = source.read("submission_state.json", {}); plan = source.read("refit_plan.json", {})
    identifier = primary["trial_id"]; expected = [{"trial_id":identifier,"weight":1.}]
    require(same(locked, {k:v for k,v in selection.get("selection_guard", {}).items() if k != "decision"}),
        "final_guard_differs_from_preconfirmation_lock")
    guard = selection["selection_guard"]; decision = guard.get("decision", {})
    require(guard.get("selection_contract") == "one_measured_atomic_recipe_with_own_exact_secondary_evidence"
        and guard.get("confirmation_used_for_search") is False
        and same(guard.get("proposal_members"), expected)
        and same(guard.get("baseline_members"), [{"trial_id":state["admission_context"]["anchor_trial_id"],"weight":1.}])
        and guard.get("proposal_postprocess") == guard.get("baseline_postprocess") == {"kind":"identity"}
        and decision.get("accepted") is True, "selected_blend_lacks_exact_final_guard")
    require(proofs and all(p["passed"] for p in proofs), "selected_whole_blend_lacks_positive_own_pairs")
    metric = state["task_context"]["metric"]; sign = -1 if metric in old.prior.MINIMIZE else 1
    if guard.get("independent_confirmation_available") is True:
        require(decision.get("comparison_count") == 1 and decision.get("metric") == metric
            and finite(decision.get("challenger_score")) and finite(decision.get("baseline_score"))
            and math.isclose(decision.get("utility_delta", math.nan), sign*(decision["challenger_score"]-decision["baseline_score"]), rel_tol=1e-9,abs_tol=1e-12)
            and decision["utility_delta"] > decision.get("minimum_gain", 0), "confirmation_numeric_receipt_mismatch")
        if decision.get("method") == "conditional_future_period_check_no_bootstrap_certainty":
            require(decision.get("earlier_rolling_evidence_confirmed") is True and decision.get("period_checks")
                and all(r.get("accepted") is True and finite(r.get("utility_delta")) and r["utility_delta"] > decision.get("minimum_gain",0)
                    for r in decision["period_checks"]), "conditional_confirmation_unproven")
        else:
            interval = decision.get("utility_delta_interval")
            require(decision.get("method") == "paired_whole_unit_percentile_bootstrap_of_raw_metric_utility_delta"
                and isinstance(interval,list) and len(interval)==2 and all(finite(x) for x in interval)
                and interval[0] > decision.get("minimum_gain",0) and interval[1] >= interval[0], "confirmation_interval_not_positive")
    else:
        require(decision.get("kind") == "adaptive_validated_primary_selection"
            and decision.get("independent_confirmation") is False and decision.get("confirmation_labels_used") is False
            and decision.get("bootstrap_performed") is False and decision.get("statistical_confidence_claimed") is False
            and decision.get("proposal_trial_ids") == [identifier]
            and finite(decision.get("primary_utility_gain")) and decision["primary_utility_gain"] > 1e-12,
            "adaptive_guard_scope_mismatch")
        if decision.get("temporal") is True:
            checked = [r for r in decision.get("checked_recipes", []) if r.get("trial_id") == identifier]
            require(len(checked)==1 and checked[0].get("earlier_rolling_evidence"), "temporal_exact_recipe_evidence_missing")
            for entry in checked[0]["earlier_rolling_evidence"]:
                match = [p for p in proofs if p["research_id"] == entry.get("research_id")]
                require(len(match)==1 and entry.get("actual_windows",0)>=2
                    and entry.get("source_sha256")==match[0]["source_sha256"]
                    and sorted(entry.get("fold_hashes",{}).values())==match[0]["split_hashes"], "temporal_pair_binding_mismatch")
    require(publication.get("source") == "full_data_refit" and publication.get("trained_prediction") is True
        and publication.get("full_refit_complete") is True and publication.get("refits_successful")==1
        and publication.get("state_sha256")==digest({k:v for k,v in publication.items() if k!="state_sha256"}),
        "publication_not_complete_refit")
    members = publication.get("members", [])
    require(len(members)==1 and members[0].get("trial_id")==identifier and members[0].get("weight")==1.
        and members[0].get("full_data_refit") is True and publication.get("run_id")==source.root.name,
        "publication_changed_locked_composition")
    require(plan.get("status")=="complete_selection_published" and plan.get("published_trial_ids")==[identifier]
        and plan.get("completed_trial_ids")==[identifier] and not plan.get("incomplete_trial_ids")
        and not plan.get("budget_excluded") and not plan.get("rejected_publications"), "partial_or_changed_refit_plan")
    refit = refits.get("refit_"+identifier)
    require(isinstance(refit,dict) and same(refit.get("candidate"),primary["candidate"])
        and same(refit.get("effective_config"),primary.get("effective_config"))
        and refit.get("purpose")=="full_refit" and refit.get("split_hash")=="full_training", "refit_recipe_changed")
    proof = _physical(source,refit,"refits/"+refit["trial_id"],base,inventory,packages)
    legacy._training(refit)
    completion = refit.get("refit_completion",{})
    require(completion.get("complete") is True and completion.get("full_training_rows") is True
        and completion.get("iterations_complete") is True and not _capacity(completion)
        and refit.get("actual_training_rows")==refit.get("actual_training_target_rows")==refit.get("metadata",{}).get("training_input_rows")
        and refit.get("actual_validation_rows")==0
        and members[0].get("fit_evidence_sha256")==proof["evidence_sha256"], "refit_completion_or_publication_source_mismatch")
    return proof


def audit(work, archive, archive_sha256):
    result = {"schema_version":1,"scope":"exact-release automatic fixed atomic-blend metadata only",
        "integrity":{"passed":False,"errors":[]},"archive_sha256":archive_sha256,
        "verified_primary_ids":[],"verified_physical_ids":[],"selected_atomic_ids":[],
        "proofs":[],"resolved_legacy_errors":[],"resolved_modern_errors":[],"source_hashes":{},
        "live_llm_actions_added":0,"quality_claim":False,
        "limitations":["Source binding and saved metadata are checked; labels/predictions and metric arithmetic over private arrays are not reopened.",
            "Full qualifier must retain every other raw failure, repair provenance, live-wire and selected-ancestry requirement.",
            "Weak individual quality is permitted only with valid execution/ancestry; the exact selected blend needs its own positive pairs, final guard and complete refit."]}
    source = Evidence(work)
    try:
        inventory = _archive(archive,archive_sha256); base, modern, legacy, v32 = _readers(); packages={}
        trials = _index(source.read("trials.json",[]))
        builtin=[r for r in trials.values() if r.get("candidate",{}).get("family")=="llm_ensemble" and r.get("origin",r["candidate"].get("origin"))=="builtin"]
        if builtin:
            state=source.read("decision_state.json",{})
            results=source.read("research_results.json",[]) if (source.root/"research_results.json").is_file() else []
            refits=_index(source.read("refits.json",[])) if (source.root/"refits.json").is_file() else {}
            publication=source.read("submission_state.json",{}); selected={m.get("trial_id") for m in publication.get("members",[])}
            require(len(builtin)==1,"multiple_automatic_attempts_are_not_supported_by_frozen_policy")
            proposal=source.read("automatic_ensemble_proposal.json",{}); primary=builtin[0]; identity=primary["trial_id"]
            members=_candidate(primary,proposal,trials,state,legacy,base)
            ancestry=base._lineage(identity,trials,state)
            member_ids={member["trial_id"] for member in members}
            for parent in ancestry:
                if parent==identity:continue
                # A completed component may descend from a failed recipe that
                # motivated a source-bound repair. Only actual blend members
                # must be complete; failed historical nodes remain diagnostics.
                # The full qualifier independently retains fresh repair proofs.
                _physical(source,trials[parent],"trials/"+_identity(parent),base,inventory,packages,
                    complete=parent in member_ids or _complete(trials[parent]))
            require(primary.get("purpose","primary_search")=="primary_search","automatic_primary_scope_changed")
            complete = _complete(primary)
            receipt = state.get("recipes",{}).get(state.get("trials",{}).get(identity),{})
            if not complete:
                require(identity not in selected and receipt.get("eligible_for_final_comparison") is False,
                    "incomplete_automatic_recipe_selected_or_admitted")
            physical=[_physical(source,primary,"trials/"+identity,base,inventory,packages,complete=complete)]
            if complete:
                legacy._training(primary)
            events=source.read("events.jsonl",[])
            marker=[e for e in events if e.get("event")=="automatic_blend_primary_completed" and e.get("trial_id")==identity]
            require(len(marker)==1 and marker[0].get("origin")=="builtin" and marker[0].get("status")==primary.get("status")
                and marker[0].get("publication_authorized") is False and marker[0].get("secondary_validation_required") is True,
                "automatic_primary_journal_missing")
            proofs,paired=_pair_proofs(source,primary,state,results,base,legacy,inventory,packages) if complete else ([],[])
            physical+=paired
            # Incomplete physical attempts are truthful diagnostics, not evidence
            # of training completion. Bind each one to the sole locked recipe;
            # retain strict complete training checks for every successful fit.
            accounted={row["trial_id"] for row in physical}
            for path in sorted((source.root/"research_fits").glob("*/evidence.json")):
                row=source.read(path.relative_to(source.root).as_posix(),{})
                if row.get("candidate",{}).get("family")!="llm_ensemble" or row.get("origin")!="builtin":continue
                require(same(row.get("candidate"),primary["candidate"])
                    and same(row.get("effective_config"),primary.get("effective_config")), "unbound_physical_automatic_recipe")
                if row["trial_id"] in accounted:continue
                done=_complete(row)
                proof=_physical(source,row,"research_fits/"+_identity(row["trial_id"]),base,inventory,packages,complete=done)
                if done:legacy._training(row)
                physical.append(proof);accounted.add(row["trial_id"])
            if identity in selected:
                physical.append(_selected(source,primary,state,proofs,refits,base,legacy,inventory,packages))
                result["selected_atomic_ids"].append(identity)
            # Full existing admission proof remains unchanged; this also checks
            # invalid nonselected ancestors and selected/eligible own pairs.
            admission=base._admission(source.root,legacy)
            require(admission["integrity"]["passed"],"frozen_whole_recipe_admission_failed:"+json.dumps(admission["integrity"]["errors"]))
            result["verified_primary_ids"].append(identity)
            result["verified_physical_ids"]=list(dict.fromkeys(p["trial_id"] for p in physical))
            result["proofs"].append({"trial_id":identity,"members":members,"ancestry":ancestry,"pairs":proofs,
                "physical":physical,"whole_recipe_admission":admission,"standalone_quality_required":False,
                "selected":identity in selected,"live_llm_origin":False,
                "primary_training_complete":complete,"diagnostic_only":not complete})
            result["resolved_legacy_errors"]=[{"reason":"atomic_recipe_integrity","trial_id":i,
                "detail":"atomic recipe lacks exact compiled LLM action"} for i in result["verified_physical_ids"]]
            result["resolved_modern_errors"]=[{"reason":"ensemble_training_integrity","trial_id":identity,
                "detail":"missing_or_ambiguous_wire_identity"}]
        result["executed_source_inventories"]=packages
        result["integrity"]["passed"]=True
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,OSError,zipfile.BadZipFile,RecursionError) as exc:
        result["integrity"]["errors"].append({"reason":"v34_atomic_builtin_proof_failed","detail":str(exc)})
        result["resolved_legacy_errors"]=[];result["resolved_modern_errors"]=[]
    result["source_hashes"]=source.hashes
    result["auditor_sha256"]=file_sha(__file__)
    return result
