"""Frozen, JSON-only audit of live planner tools and their saved execution trail.

No labels, predictions, pickles, model imports, network or benchmark history are
read. Saved worker metadata is checked for consistency, not independently rerun.
The pure V27 wire/OOF validators are reused; that historical file is unchanged.
Outer diagnostics accept already computed scores only after a twelve-key barrier.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
from collections import Counter
from pathlib import Path

try:
    from . import audit_v27_ensembles as previous
except ImportError:
    import audit_v27_ensembles as previous

TOOLS = previous.TOOLS
RECIPE_KEYS = previous.RECIPE_KEYS | {"ensemble"}
COUNTED_FAMILIES = previous.LOCK_COUNTS | {"tabm"}
MINIMIZE = previous.MINIMIZE
sha, exact, finite = previous.sha, previous.exact, previous.finite
SCOPE = "saved inner evidence; no labels, predictions, models, external scores or causal attribution"
V29_ARCHIVE_SHA256 = "c0a268c17227048f8c7a52c201ad569f958d319f5348b0f6b8517df7d47998d7"
LEGACY_AUDITOR_SHA256 = "2b434976eef96b4a5ebed7bf9d57106e0c963853f9bd1abc44902e6c23a8f98f"


def _rows(value):
    return value if isinstance(value, list) else []


def _object(value):
    return value if isinstance(value, dict) else {}


def _reject_constant(value):
    raise ValueError("Nonfinite JSON constant")


class Evidence:
    def __init__(self, path):
        self.root = Path(path).resolve()
        self.hashes, self.errors, self.missing = {}, [], []

    def read(self, relative, default):
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root) or path.suffix not in {".json", ".jsonl"}:
            self.errors.append({"reason": "unsafe_evidence_path", "file": relative})
            return copy.deepcopy(default)
        if not path.is_file():
            self.missing.append(relative)
            return copy.deepcopy(default)
        try:
            raw = path.read_bytes()
            self.hashes[relative] = hashlib.sha256(raw).hexdigest()
            if path.suffix == ".jsonl":
                value = [json.loads(line, parse_constant=_reject_constant) for line in raw.decode().splitlines() if line.strip()]
                if any(not isinstance(row, dict) for row in value):
                    raise ValueError("Expected JSON object events")
            else:
                value = json.loads(raw, parse_constant=_reject_constant)
            if type(value) is not type(default):
                raise ValueError("Unexpected evidence root type")
            if isinstance(value, list) and any(not isinstance(row, dict) for row in value):
                raise ValueError("Expected object records")
            return value
        except (OSError, UnicodeError, ValueError, TypeError, RecursionError):
            self.errors.append({"reason": "invalid_evidence_json", "file": relative})
            return copy.deepcopy(default)


def _decode(text):
    """Consume one top-level JSON answer, never reinterpret its nested objects."""
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            stripped = "\n".join(lines[1:-1])
    try:
        value = json.loads(stripped, parse_constant=_reject_constant)
    except (ValueError, TypeError, RecursionError):
        # The runtime permits leading prose. Only its first JSON root is used.
        positions = [i for i, c in enumerate(stripped) if c in "{["]
        if not positions:
            return None
        try:
            value, end = json.JSONDecoder(parse_constant=_reject_constant).raw_decode(stripped[positions[0]:])
        except (ValueError, TypeError, RecursionError):
            return None
        if any(c in stripped[positions[0] + end:] for c in "{["):
            return None
    return value if isinstance(value, (dict, list)) else None


def _index(rows, name, errors):
    indexed = {}
    for row in rows:
        key = row.get("trial_id")
        if not isinstance(key, str) or not key or key in indexed:
            errors.append({"reason": "duplicate_or_invalid_" + name + "_id", "trial_id": key})
        else:
            indexed[key] = row
    return indexed


def _one(rows, predicate):
    matches = [row for row in rows if predicate(row)]
    if len(matches) != 1:
        raise ValueError("missing_or_ambiguous_wire_identity")
    return matches[0]


def _wire(audit, events):
    call, request_hash = audit.get("call"), audit.get("request_sha256")
    if type(call) is not int or call < 1 or not isinstance(request_hash, str) or len(request_hash) != 64:
        raise ValueError("missing_fresh_request_identity")
    request = _one(events, lambda row: row.get("event") == "request" and row.get("call") == call
                   and row.get("request_sha256") == request_hash)
    context = _one(events, lambda row: row.get("event") == "request_context" and row.get("call") == call
                   and row.get("payload_sha256") == request.get("payload_sha256"))
    response = _one(events, lambda row: row.get("event") == "response" and row.get("call") == call
                    and row.get("request_sha256") == request_hash and row.get("status") == "ok")
    payload = context.get("payload")
    if not isinstance(payload, dict):
        raise ValueError("invalid_request_payload")
    digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()
    if digest != request.get("payload_sha256"):
        raise ValueError("request_payload_hash_mismatch")
    facts = payload.get("observed_facts", [])
    if not exact(facts, _object(request.get("evidence_summary")).get("observed_facts", [])):
        raise ValueError("request_fact_catalogue_mismatch")
    if audit.get("observed_facts_sha256") != sha(facts):
        raise ValueError("proposal_fact_catalogue_hash_mismatch")
    parsed = _decode(response.get("response"))
    if parsed is None:
        raise ValueError("provider_output_missing_or_ambiguous")
    return parsed, {"call": call, "request_sha256": request_hash, "payload_sha256": digest,
        "response_model": response.get("response_model"),
        "response_text_sha256": hashlib.sha256(response["response"].encode()).hexdigest(),
        "observed_facts_sha256": sha(facts)}, facts


def _claims(candidate, facts):
    catalogue = {row.get("fact_id"): row.get("value") for row in facts if isinstance(row, dict)}
    claims = candidate.get("evidence_claims", [])
    if len(catalogue) != len(facts) or not isinstance(claims, list):
        return False
    return all(isinstance(row, dict) and row.get("fact_id") in catalogue and (
        math.isclose(row["value"], catalogue[row["fact_id"]], abs_tol=1e-6, rel_tol=0.)
        if finite(row.get("value")) and finite(catalogue.get(row.get("fact_id"))) else
        exact(row.get("value"), catalogue[row["fact_id"]])) for row in claims)


def _merge(base, patch):
    out = copy.deepcopy(base) if isinstance(base, dict) else {}
    for key, value in patch.items():
        if exact(value, {"$delete": True}):
            out.pop(key, None)
        elif isinstance(value, dict):
            out[key] = _merge(out.get(key), value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _contains(observed, intended):
    """Normalization may append documented defaults but never change input values."""
    if isinstance(intended, dict):
        return isinstance(observed, dict) and all(key in observed and _contains(observed[key], value)
                                                for key, value in intended.items())
    return exact(observed, intended)


def _intent_matches(raw, accepted, trials):
    if not isinstance(raw, dict) or raw.get("parent_id") != accepted.get("parent_id"):
        return False
    if not exact(raw.get("evidence_claims", []), accepted.get("evidence_claims", [])):
        return False
    if isinstance(raw.get("overrides"), dict):
        parent = trials.get(raw.get("parent_id"), {}).get("candidate")
        if not isinstance(parent, dict):
            return False
        intended = _merge({key: value for key, value in parent.items() if key in RECIPE_KEYS}, raw["overrides"])
    else:
        intended = {key: value for key, value in raw.items() if key in RECIPE_KEYS}
    # These bytes are separately generated after planning; the planner's source
    # request does not itself prove their implementation or application.
    for key in ("feature_code", "feature_code_sha256"):
        intended.pop(key, None)
    return intended.get("family") == accepted.get("family") and _contains(accepted, intended)


def _recipe_key(candidate):
    return sha({key: value for key, value in candidate.items() if key in RECIPE_KEYS
                and key not in {"feature_code", "feature_code_sha256"}})


def _parents(row):
    candidate = _object(row.get("candidate"))
    return [identifier for identifier in [candidate.get("parent_id"), *_rows(candidate.get("reference_ids")),
        *[member.get("trial_id") for member in _rows(_object(candidate.get("ensemble")).get("members")) if isinstance(member, dict)]]
        if isinstance(identifier, str) and identifier]


def _ancestry(identifier, trials, errors):
    found, active = set(), set()
    def visit(key):
        if key in active:
            errors.append({"reason": "ancestry_cycle", "trial_id": key})
            return
        if key in found:
            return
        found.add(key)
        if key not in trials:
            errors.append({"reason": "missing_ancestor", "trial_id": key})
            return
        active.add(key)
        for parent in _parents(trials[key]):
            visit(parent)
        active.remove(key)
    visit(identifier)
    return sorted(found)


def _locked_member(member, trials):
    row = trials.get(member.get("trial_id"), {})
    if row.get("status") != "ok" or row.get("worker_started") is not True or row.get("training_completed") is not True:
        raise ValueError("ensemble_member_not_successfully_trained")
    original = _object(row.get("candidate"))
    if original.get("family") in {None, "llm_ensemble"}:
        raise ValueError("invalid_or_nested_ensemble_member")
    expected = {key: copy.deepcopy(value) for key, value in original.items() if key in previous.RECIPE_KEYS}
    expected.setdefault("params", {}); expected.setdefault("features", {})
    expected.setdefault("target_transform", "none")
    expected["class_weight_power"] = float(expected.get("class_weight_power", 0.))
    if original["family"] in COUNTED_FAMILIES:
        best = row.get("best_iteration")
        if type(best) is not int or best < 1:
            raise ValueError("missing_observed_member_iteration_count")
        expected["params"]["best_iteration"] = best
    if expected.get("feature_code"):
        expected["feature_code_sha256"] = hashlib.sha256(expected["feature_code"].encode()).hexdigest()
    if not exact(member.get("recipe"), expected):
        raise ValueError("embedded_member_differs_from_locked_source")


def _tabm_training(row):
    state = _object(_object(row.get("metadata")).get("tabm"))
    trained = row.get("status") == "ok" and row.get("training_completed") is True and row.get("worker_started") is True
    neural = trained and state.get("neural_model_trained") is True
    if trained and not neural and state.get("model") != "constant_single_training_class":
        raise ValueError("successful_tabm_missing_neural_or_explicit_constant_metadata")
    if neural:
        if state.get("device") != "cpu" or state.get("no_runtime_downloads") is not True:
            raise ValueError("tabm_runtime_contract_mismatch")
        if state.get("best_epoch") != row.get("best_iteration") or not isinstance(state.get("best_epoch"), int) or state["best_epoch"] < 1:
            raise ValueError("tabm_checkpoint_identity_mismatch")
        if _object(state.get("preprocessing")).get("fit_rows_source") != "training_only":
            raise ValueError("tabm_preprocessing_scope_unverified")
        if row.get("purpose") == "full_refit" and not (
                state.get("full_refit") is True and state.get("validation_labels_used") is False
                and state.get("stop_reason") == "fixed_epochs_completed"
                and state.get("epochs_completed") == state.get("fixed_epochs_requested") == row.get("best_iteration")):
            raise ValueError("tabm_incomplete_or_label_using_full_refit")
    return {"trained_neural": neural, "constant_single_class": trained and not neural,
        **{key: state.get(key) for key in ("best_epoch", "epochs_completed", "optimizer_updates", "best_validation_metric",
            "selection_target_transform", "objective", "stop_reason", "train_rows", "valid_rows", "full_refit",
            "validation_labels_used", "fixed_epochs_requested", "device", "config")}}


def _audit_run(path):
    """Audit one internal work directory. Never discovers evaluator/outer files."""
    source = Evidence(path); errors = source.errors
    trials = source.read("trials.json", []); events = source.read("llm_events.jsonl", [])
    results = source.read("research_results.json", []); refits = source.read("refits.json", [])
    journal = source.read("events.jsonl", []); report = source.read("report.json", {})
    selection = source.read("selection.json", {}); publication = source.read("submission_state.json", {})
    decisions = source.read("decision_state.json", {})
    indexed = _index(trials, "trial", errors)
    refit_index = _index(refits, "refit", errors)
    _index(results, "research", errors)
    requests = [r for r in events if r.get("event") == "request"]
    responses = [r for r in events if r.get("event") == "response"]
    raw_tabm, accepted_tabm, actions, compiled = [], [], [], []
    for response in responses:
        parsed = _decode(response.get("response"))
        values = parsed.get("candidates", []) if isinstance(parsed, dict) else parsed
        for number, value in enumerate(_rows(values)):
            if isinstance(value, dict) and (value.get("family") == "tabm" or
                    indexed.get(value.get("parent_id"), {}).get("candidate", {}).get("family") == "tabm"):
                raw_tabm.append({"call": response.get("call"), "candidate_index": number,
                    "response_status": response.get("status"), "intent_sha256": sha(value)})
    for event in events:
        if event.get("event") == "proposals":
            for candidate in _rows(event.get("accepted")):
                if not isinstance(candidate, dict) or candidate.get("family") != "tabm":
                    continue
                proof = {"verified": False, "recipe_key": _recipe_key(candidate),
                    "effective_config": candidate.get("effective_config"), "parent_id": candidate.get("parent_id")}
                try:
                    parsed, wire, facts = _wire(_object(candidate.get("evidence_audit")), events)
                    raw = parsed.get("candidates", []) if isinstance(parsed, dict) else parsed
                    matches = [i for i, value in enumerate(_rows(raw)) if _intent_matches(value, candidate, indexed)]
                    if len(matches) != 1 or not _claims(candidate, facts):
                        raise ValueError("accepted_tabm_not_unique_provider_intent")
                    proof.update(wire, verified=True, candidate_index=matches[0])
                except (ValueError, TypeError, KeyError) as exc:
                    errors.append({"reason": "tabm_proposal_provenance", "detail": str(exc)})
                accepted_tabm.append(proof)
        elif event.get("event") == "research_action_proposed" and _object(event.get("action")).get("tool") in TOOLS:
            action = event["action"]
            item = {"tool": action["tool"], "verified": False, "action": previous.action_identity(action)}
            try:
                proof = previous._request_proof(action, requests,
                    [row for row in events if row.get("event") == "request_context"], responses)
                item.update(proof, verified=True)
            except (ValueError, TypeError, KeyError) as exc:
                errors.append({"reason": "ensemble_action_provenance", "detail": str(exc)})
            actions.append(item)
    for result in results:
        if result.get("tool") not in {"propose_blend", "propose_stack"} or result.get("status") != "compiled":
            continue
        try:
            action = previous.action_identity(result.get("action"))
            proof = _one(actions, lambda row: row["verified"] and exact(row["action"], action)
                and row.get("call") == _object(result.get("evidence_audit")).get("call")
                and row.get("request_sha256") == _object(result.get("evidence_audit")).get("request_sha256"))
            if result.get("initiator") != "llm" or result.get("new_training_performed") is not False:
                raise ValueError("ensemble_compilation_scope_mismatch")
            compiled.append({"result_id": result.get("trial_id"), **proof})
        except (ValueError, TypeError, KeyError) as exc:
            errors.append({"reason": "ensemble_compilation_provenance", "trial_id": result.get("trial_id"), "detail": str(exc)})
    tabm_rows, ensembles, comparisons = [], [], []
    direct_tabm = set()
    for row in trials:
        candidate = _object(row.get("candidate")); identifier = row.get("trial_id")
        if candidate.get("family") == "tabm":
            receipt = _object(candidate.get("evidence_audit"))
            proofs = [p for p in accepted_tabm if p["verified"] and p.get("call") == receipt.get("call")
                and p.get("request_sha256") == receipt.get("request_sha256")
                and (p["recipe_key"] == _recipe_key(candidate) or
                     isinstance(p.get("effective_config"), dict) and exact(p["effective_config"], row.get("effective_config")))]
            direct = row.get("origin", candidate.get("origin")) == "llm" and len(proofs) == 1
            if direct:
                direct_tabm.add(identifier)
            elif row.get("origin", candidate.get("origin")) == "llm":
                errors.append({"reason": "llm_tabm_trial_unlinked_to_accepted_proposal", "trial_id": identifier})
            item = {"trial_id": identifier, "status": row.get("status"), "origin": row.get("origin"),
                "direct_live_llm_recipe": direct, "provider_proof": proofs[0] if direct else None,
                "score": row.get("score"), "utility": row.get("utility"), "split_hash": row.get("split_hash"),
                "recipe_sha256": _recipe_key(candidate), "effective_parent_diff": row.get("effective_parent_diff")}
            try:
                item["training"] = _tabm_training(row)
            except (ValueError, TypeError, KeyError) as exc:
                errors.append({"reason": "tabm_training_integrity", "trial_id": identifier, "detail": str(exc)})
            tabm_rows.append(item)
            parent = indexed.get(candidate.get("parent_id"), {})
            if (row.get("status") == parent.get("status") == "ok" and finite(row.get("utility"))
                    and finite(parent.get("utility")) and isinstance(row.get("split_hash"), str)
                    and row.get("split_hash") == parent.get("split_hash")):
                comparisons.append({"kind": "tabm_vs_observed_parent", "trial_id": identifier,
                    "comparator_trial_id": parent.get("trial_id"), "utility_delta": row["utility"] - parent["utility"],
                    "split_hash": row["split_hash"], "scope": "adaptive primary split; whole-recipe comparison, not causal attribution"})
        if candidate.get("family") == "llm_ensemble":
            spec = _object(candidate.get("ensemble")); kind = "stack" if spec.get("method") == "stack" else "oof_blend" if spec.get("weight_mode") == "oof" else "fixed_blend"
            item = {"trial_id": identifier, "kind": kind, "status": row.get("status"), "score": row.get("score"),
                "utility": row.get("utility"), "member_ids": [m.get("trial_id") for m in _rows(spec.get("members"))],
                "seed_weights": spec.get("weights"), "verified_live_action": False}
            try:
                receipt = _object(candidate.get("evidence_audit"))
                proof = _one(compiled, lambda p: p.get("call") == receipt.get("call") and p.get("request_sha256") == receipt.get("request_sha256")
                    and set(p["action"]["member_ids"]) == set(item["member_ids"]))
                action = proof["action"]
                if (action["tool"] == "propose_stack") != (kind == "stack"):
                    raise ValueError("ensemble_kind_differs_from_live_action")
                if kind != "stack":
                    weight_map = dict(zip(action["member_ids"], previous.normalized_weights(action["weights"])))
                    if any(not previous.same(weight_map[key], weight) for key, weight in zip(item["member_ids"], spec["weights"])) or len(spec["weights"]) != len(item["member_ids"]):
                        raise ValueError("ensemble_weights_differ_from_live_action")
                    if action.get("weight_mode", "fixed") != spec.get("weight_mode", "fixed"):
                        raise ValueError("ensemble_weight_mode_differs_from_live_action")
                elif not exact(action.get("meta"), spec.get("meta")):
                    raise ValueError("stack_meta_differs_from_live_action")
                if kind in {"stack", "oof_blend"} and action.get("folds", 3) != spec.get("folds", 3):
                    raise ValueError("ensemble_folds_differ_from_live_action")
                for member in spec["members"]:
                    _locked_member(member, indexed)
                item.update(verified_live_action=True, provider_proof=proof)
                if row.get("status") == "ok":
                    if row.get("training_completed") is not True or row.get("worker_started") is not True:
                        raise ValueError("successful_ensemble_not_trained")
                    item["training"] = previous._training(row)
            except (ValueError, TypeError, KeyError, IndexError) as exc:
                errors.append({"reason": "ensemble_training_integrity", "trial_id": identifier, "detail": str(exc)})
            ensembles.append(item)
            members = [indexed.get(key, {}) for key in item["member_ids"]]
            if finite(row.get("utility")) and members and all(finite(m.get("utility")) and m.get("split_hash") == row.get("split_hash") for m in members):
                best = max(members, key=lambda m: m["utility"])
                comparisons.append({"kind": "atomic_vs_best_source_member", "trial_id": identifier, "comparator_trial_id": best["trial_id"],
                    "utility_delta": row["utility"] - best["utility"], "split_hash": row.get("split_hash"),
                    "scope": "adaptive primary split; source members versus locked-count retraining; descriptive, not causal"})
    for row in tabm_rows:
        lineage = _ancestry(row["trial_id"], indexed, errors)
        row["live_llm_tabm_ancestor_ids"] = sorted((set(lineage) - {row["trial_id"]}) & direct_tabm)
        row["builtin_mutant_of_live_llm_tabm"] = bool(row["live_llm_tabm_ancestor_ids"] and not row["direct_live_llm_recipe"])
    physical = []
    for directory in ("research_fits", "screen_fits"):
        for path in sorted((source.root / directory).glob("*/evidence.json")):
            physical.append(source.read(path.relative_to(source.root).as_posix(), {}))
    for row in refits + physical:
        family = _object(row.get("candidate")).get("family")
        try:
            if family == "tabm":
                _tabm_training(row)
            elif family == "llm_ensemble" and row.get("status") == "ok":
                previous._training(row)
        except (ValueError, TypeError, KeyError) as exc:
            errors.append({"reason": "physical_fit_integrity", "trial_id": row.get("trial_id"), "detail": str(exc)})
    targeted = {row["trial_id"] for row in tabm_rows + ensembles}
    checks = []
    for result in results:
        action = _object(result.get("action")); candidate_id = action.get("trial_id")
        if candidate_id in targeted:
            validation = _object(_object(result.get("diagnostics")).get("validation_audit"))
            checks.append({"result_id": result.get("trial_id"), "candidate_trial_id": candidate_id,
                "comparator_trial_id": action.get("baseline_trial_id"), "tool": result.get("tool"),
                "initiator": result.get("initiator"), "status": result.get("status"),
                "actual_model_fits": result.get("actual_model_fits"), "cached_from": result.get("cached_from"),
                "validation_audit": validation, "scope": "recorded adaptive matched comparison, exact comparator/splits only"})
    admissions = {}
    for identifier in targeted:
        key = _object(decisions.get("trials")).get(identifier)
        record = _object(_object(decisions.get("recipes")).get(key))
        admissions[identifier] = {"recorded": bool(record), **{key: record.get(key) for key in (
            "recipe_fingerprint", "admission_state", "eligible_for_final_comparison", "reason_codes",
            "code_ablation_state", "requires_code_ablation", "missing_evidence", "comparison_groups")}}
    guard = _object(selection.get("selection_guard", _object(report.get("selection")).get("selection_guard")))
    if guard.get("confirmation_used_for_search") is True:
        errors.append({"reason": "confirmation_labels_used_for_adaptive_search"})
    selected = []
    for member in _rows(publication.get("members")):
        if not isinstance(member, dict):
            errors.append({"reason": "invalid_publication_member"}); continue
        identifier, weight = member.get("trial_id"), member.get("weight")
        if not finite(weight) or weight <= 0:
            errors.append({"reason": "invalid_publication_weight", "trial_id": identifier}); continue
        ancestry = _ancestry(identifier, indexed, errors)
        row = indexed.get(identifier, {}); recipe = _object(row.get("candidate")); spec = _object(recipe.get("ensemble"))
        executed = refit_index.get("refit_" + identifier, {}) if member.get("full_data_refit") is True else row
        if executed.get("status") != "ok" or executed.get("training_completed") is not True:
            errors.append({"reason": "published_member_lacks_successful_execution", "trial_id": identifier})
        evidence_hash_verified = None
        if member.get("fit_evidence_sha256"):
            relative = ("refits/refit_" if member.get("full_data_refit") is True else "trials/") + identifier + "/evidence.json"
            source.read(relative, {})
            evidence_hash_verified = source.hashes.get(relative) == member["fit_evidence_sha256"]
            if not evidence_hash_verified:
                errors.append({"reason": "published_fit_evidence_hash_mismatch", "trial_id": identifier})
        leaf_weights = None
        if recipe.get("family") == "llm_ensemble" and spec.get("method") == "blend":
            weights = _object(executed.get("metadata")).get("learned_weights") if spec.get("weight_mode") == "oof" else spec.get("weights")
            if isinstance(weights, list) and len(weights) == len(_rows(spec.get("members"))) and all(finite(w) and w >= 0 for w in weights):
                leaf_weights = [{"trial_id": m["trial_id"], "effective_weight": weight * w,
                    "family": _object(m.get("recipe")).get("family")} for m, w in zip(spec["members"], weights)]
        elif recipe.get("family") != "llm_ensemble":
            leaf_weights = [{"trial_id": identifier, "effective_weight": weight, "family": recipe.get("family")}]
        selected.append({"trial_id": identifier, "weight": weight, "family": recipe.get("family"),
            "full_data_refit": member.get("full_data_refit"), "ancestry_trial_ids": ancestry,
            "fit_evidence_hash_verified": evidence_hash_verified,
            "live_llm_tabm_ancestor_ids": sorted(set(ancestry) & direct_tabm), "leaf_weights": leaf_weights,
            "weight_interpretation": "stack inputs have no scalar convex weight" if leaf_weights is None else
                "multiplicative composition weights; not feature/model causal contribution"})
    if selected and not math.isclose(sum(row["weight"] for row in selected), 1., abs_tol=1e-8):
        errors.append({"reason": "publication_weights_do_not_sum_to_one"})
    required = [name for name in ("trials.json", "events.jsonl", "report.json", "submission_state.json") if name in source.missing]
    if report.get("requested_llm", report.get("llm_enabled")) is True and "llm_events.jsonl" in source.missing:
        required.append("llm_events.jsonl")
    for name in required:
        errors.append({"reason": "missing_required_evidence", "file": name})
    return {"schema_version": 1, "scope": SCOPE,
        "auditor_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "dependencies_sha256": {"audit_v27_ensembles.py": hashlib.sha256(Path(previous.__file__).read_bytes()).hexdigest()},
        "source_hashes": source.hashes,
        "completeness": {"finished_event_observed": any(row.get("event") == "finished" for row in journal),
            "report_status": report.get("status"), "missing_required_files": required},
        "counts": {"provider_requests": len(requests), "successful_provider_responses": sum(row.get("status") == "ok" for row in responses),
            "raw_tabm_proposals": len(raw_tabm), "verified_accepted_tabm_proposals": sum(row["verified"] for row in accepted_tabm),
            "tabm_primary_attempts": len(tabm_rows), "tabm_primary_neural_trained": sum(_object(row.get("training")).get("trained_neural") is True for row in tabm_rows),
            "direct_live_llm_tabm_trials": len(direct_tabm), "builtin_tabm_mutants": sum(row["builtin_mutant_of_live_llm_tabm"] for row in tabm_rows),
            "verified_tool_actions": dict(Counter(row["tool"] for row in actions if row["verified"])),
            "primary_atomic_attempts": dict(Counter(row["kind"] for row in ensembles)),
            "successful_primary_atomic_trials": sum(row.get("status") == "ok" and "training" in row for row in ensembles)},
        "raw_tabm_proposals": raw_tabm, "accepted_tabm_proposals": accepted_tabm,
        "tabm_trials": tabm_rows, "ensemble_actions": actions, "compiled_ensembles": compiled, "ensemble_trials": ensembles,
        "recorded_inner_comparisons": comparisons, "secondary_checks": checks,
        "admission_context": decisions.get("admission_context"), "admissions": admissions,
        "confirmation": {key: guard.get(key) for key in ("kind", "baseline_members", "proposal_members", "decision",
            "baseline_search_score", "proposal_search_score", "eligible_trial_ids", "confirmation_used_for_search")},
        "final_selection": {"members": selected, "publication_source": publication.get("source"),
            "trained_prediction": publication.get("trained_prediction"), "full_refit_complete": publication.get("full_refit_complete")},
        "execution_failures": [{"trial_id": row.get("trial_id"), "family": _object(row.get("candidate")).get("family"),
            "status": row.get("status"), "category": _object(row.get("failure")).get("category")}
            for row in trials + refits + physical if row.get("status") != "ok"],
        "provider_failures": [{key: row.get(key) for key in ("call", "purpose", "status", "http_status", "stop_reason")}
            for row in responses if row.get("status") != "ok"],
        "integrity": {"passed": not errors, "errors": errors},
        "limitations": ["No tool use is a valid observed outcome; missing proof is never converted into tool use.",
            "Provider/model names are recorded receipts, not independent verification of the remote service identity.",
            "Worker metadata and source hashes are consistency evidence; no private arrays or fits are replayed.",
            "An inherited evidence_audit does not prove a fresh LLM instruction to a builtin mutant.",
            "Ancestry and composition weights are not causal attribution. Primary/secondary gains are adaptive.",
            "Outer comparisons require the separate completed twelve-attempt barrier and cannot choose or alter submitted models."]}


def audit_run(path):
    """Fail closed on malformed schema without stopping the twelve-run runner."""
    try:
        return _audit_run(path)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, RecursionError) as exc:
        return {"schema_version": 1, "scope": SCOPE,
            "auditor_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "integrity": {"passed": False, "errors": [{"reason": "unsupported_or_malformed_evidence_schema",
                "exception_type": type(exc).__name__}]}, "completeness": {"audit_completed": False},
            "counts": {}, "limitations": ["Malformed input prevents a complete audit; no tool-use or quality claim is established."]}


def audit_ensembles(path, *, archive_sha256, raw_audit=None):
    """Rerun every frozen V27 check with only V29's TabM family extension.

    The runner verifies archive bytes before passing their digest. Both that
    digest and the historical verifier source are pinned here. A private module
    namespace prevents changes to the historical audits of V22/V28. No error is
    waived or removed by text matching: all wire/recipe/fit checks run again.
    """
    if archive_sha256 != V29_ARCHIVE_SHA256:
        raise ValueError("TabM audit extension requires the exact frozen V29 archive")
    helper_path = Path(previous.__file__)
    if hashlib.sha256(helper_path.read_bytes()).hexdigest() != LEGACY_AUDITOR_SHA256:
        raise ValueError("Frozen legacy ensemble verifier source changed")
    spec = importlib.util.spec_from_file_location("_v29_private_ensemble_audit", helper_path)
    private = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(private)
    private.BASES = private.BASES | {"tabm"}
    private.LOCK_COUNTS = private.LOCK_COUNTS | {"tabm"}
    raw = previous.audit_run(path) if raw_audit is None else copy.deepcopy(raw_audit)
    adapted = private.audit_run(path)
    adapted["raw_before_tabm_family_extension"] = raw
    adapted["v29_tabm_family_extension"] = {"archive_sha256": archive_sha256,
        "legacy_auditor_sha256": LEGACY_AUDITOR_SHA256, "added_base_families": ["tabm"],
        "added_locked_iteration_families": ["tabm"], "all_other_checks_unchanged": True,
        "adapter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    return adapted


def outer_diagnostics(score_rows, *, expected_keys, terminal_keys):
    """Pure post-barrier arithmetic; callers own score/receipt collection.

    Each score row identifies run_key, component_id, metric and score. The final
    submitted ensemble uses component_id='submission'. No winner is selected.
    """
    expected, terminal = list(expected_keys), list(terminal_keys)
    if len(expected) != 12 or len(set(expected)) != 12 or len(terminal) != 12 or set(terminal) != set(expected):
        raise ValueError("Exactly twelve unique predeclared attempts must be terminal before outer diagnostics")
    by_run, seen = {}, set()
    for row in score_rows:
        key = (row.get("run_key"), row.get("component_id"))
        if key in seen or key[0] not in set(expected) or not isinstance(key[1], str) or not finite(row.get("score")):
            raise ValueError("Invalid or duplicate component score identity")
        seen.add(key); by_run.setdefault(key[0], []).append(row)
    deltas = []
    for key, rows in by_run.items():
        submission = _one(rows, lambda row: row.get("component_id") == "submission")
        for row in rows:
            if row.get("metric") != submission.get("metric"):
                raise ValueError("Cannot compare unlike metrics")
            if row is not submission:
                sign = -1 if row["metric"] in MINIMIZE else 1
                deltas.append({"run_key": key, "component_id": row["component_id"], "metric": row["metric"],
                    "submission_score": submission["score"], "component_score": row["score"],
                    "submission_minus_component_utility": sign * (submission["score"] - row["score"])})
    return {"scope": "post-barrier external descriptive comparisons; no model selection, counterfactual or causal attribution",
        "terminal_keys": sorted(terminal), "deltas": deltas, "publication_authorized": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path); parser.add_argument("--output", type=Path)
    args = parser.parse_args(); result = audit_run(args.work)
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0 if result["integrity"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
