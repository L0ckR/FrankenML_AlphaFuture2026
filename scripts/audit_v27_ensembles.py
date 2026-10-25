"""JSON-only V27 ensemble evidence audit. Never loads data, models or predictions.

The saved worker metadata is audited for consistency, not independently rerun.
This supplement can repair only explicitly enumerated legacy schema gaps. It
cannot turn a missing action, changed fact, failed fit or quality loss into PASS.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

TOOLS = {"inspect_ensemble", "propose_blend", "propose_stack"}
BASES = {"catboost", "lightgbm", "xgboost", "extra_trees", "histgb", "linear",
         "text_linear", "gaussian_nb", "linear_svm", "knn"}
LOCK_COUNTS = BASES - {"linear", "gaussian_nb", "linear_svm", "knn"}
RECIPE_KEYS = {"family", "params", "features", "target_transform", "class_weight_power",
               "max_class_weight", "cleaning", "feature_code", "feature_code_sha256"}
MINIMIZE = {"rmse", "mse", "mae", "rmsle", "mape", "log_loss"}
MISSING = object()


def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def same(a, b):
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if finite(a) and finite(b):
        return math.isclose(a, b, abs_tol=1e-10, rel_tol=0.)
    return type(a) is type(b) and a == b


def exact(a, b):
    """Type-aware executable identity, including float/count unions."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return set(a) == set(b) and all(exact(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(exact(x, y) for x, y in zip(a, b))
    return a == b


def normalized_weights(values):
    if not isinstance(values, list) or not values or any(not finite(v) or v <= 0 for v in values):
        raise ValueError("invalid positive seed weights")
    largest = max(values)
    total = math.fsum(v / largest for v in values)
    return [float(format((v / largest) / total, ".15g")) for v in values]


def action_identity(action):
    """Ignore prose/owner annotations; preserve aligned member order and intent."""
    if not isinstance(action, dict) or action.get("tool") not in TOOLS:
        raise ValueError("not an ensemble action")
    value = {k: copy.deepcopy(v) for k, v in action.items()
             if k not in {"reason", "evidence_claims", "evidence_audit"}}
    if "weights" in value:
        value["weights"] = normalized_weights(value["weights"])
    if value["tool"] == "propose_stack":
        value.setdefault("folds", 3)
        if isinstance(value.get("meta"), dict):
            key = "alpha" if value["meta"].get("kind") == "ridge" else "C"
            if finite(value["meta"].get(key)):
                value["meta"][key] = float(value["meta"][key])
    if value["tool"] == "propose_blend":
        if value.get("weight_mode", "fixed") == "fixed":
            value.pop("weight_mode", None)
        else:
            value.setdefault("folds", 3)
    return value


def decoded_response(text):
    if not isinstance(text, str):
        return None
    decoder = json.JSONDecoder()
    # Equivalent JSON-object extraction, without executing code or accepting
    # multiple contradictory JSON answers. Truncated responses remain unknown.
    found = []
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except ValueError:
            continue
        if isinstance(value, dict) and any(k in value for k in ("research_actions", "candidates", "decision")):
            found.append(value)
    return found[0] if len(found) == 1 else None


class Evidence:
    """Allowlisted contained JSON reads; no arbitrary paths from a journal."""
    def __init__(self, work):
        self.work = Path(work).resolve()
        self.hashes = {}

    def read(self, relative, default):
        path = (self.work / relative).resolve()
        if not path.is_relative_to(self.work) or path.suffix not in {".json", ".jsonl"}:
            raise ValueError("Evidence path escaped JSON-only run scope")
        if not path.exists():
            return copy.deepcopy(default)
        raw = path.read_bytes()
        self.hashes[str(path.relative_to(self.work))] = hashlib.sha256(raw).hexdigest()
        reject = lambda value: (_ for _ in ()).throw(ValueError("Nonfinite JSON: " + value))
        if path.suffix == ".jsonl":
            return [json.loads(line, parse_constant=reject) for line in raw.decode().splitlines() if line.strip()]
        return json.loads(raw, parse_constant=reject)


def _index(rows, name, errors):
    result = {}
    for row in rows:
        key = row.get("trial_id") if isinstance(row, dict) else None
        if not isinstance(key, str) or not key or key in result:
            errors.append({"reason": "invalid_or_duplicate_" + name + "_id", "trial_id": key})
        else:
            result[key] = row
    return result


def _member_source(identifier, trials):
    row = trials.get(identifier, {})
    recipe = row.get("candidate", {})
    if (row.get("status") != "ok" or row.get("worker_started") is not True
            or row.get("training_completed") is not True
            or row.get("purpose", "primary_search") != "primary_search"
            or recipe.get("family") not in BASES or not finite(row.get("score"))):
        raise ValueError("member is not a successful ordinary primary model")
    return row


def _locked_member(member, trials):
    identifier, recipe = member.get("trial_id"), member.get("recipe")
    row = _member_source(identifier, trials)
    original = row["candidate"]
    expected = {k: copy.deepcopy(v) for k, v in original.items() if k in RECIPE_KEYS}
    expected.setdefault("params", {})
    expected.setdefault("features", {})
    expected.setdefault("target_transform", "none")
    expected["class_weight_power"] = float(expected.get("class_weight_power", 0.))
    if original["family"] in LOCK_COUNTS:
        if type(row.get("best_iteration")) is not int or row["best_iteration"] < 1:
            raise ValueError("missing measured member iteration count")
        expected["params"]["best_iteration"] = row["best_iteration"]
    if expected.get("feature_code"):
        digest = hashlib.sha256(expected["feature_code"].encode()).hexdigest()
        if row.get("feature_applied") is not True or row.get("feature_code_sha256") != digest:
            raise ValueError("member generated source lacks execution/hash evidence")
        expected["feature_code_sha256"] = digest
    if not exact(recipe, expected):
        raise ValueError("embedded recipe differs from locked successful member")
    return row


def _request_proof(action, requests, contexts, responses):
    audit = action.get("evidence_audit") or {}
    call, request_sha = audit.get("call"), audit.get("request_sha256")
    matching = [r for r in requests if r.get("call") == call and r.get("request_sha256") == request_sha]
    if type(call) is not int or len(matching) != 1:
        raise ValueError("action lacks unique fresh request identity")
    request = matching[0]
    context = [r for r in contexts if r.get("call") == call and r.get("payload_sha256") == request.get("payload_sha256")]
    response = [r for r in responses if r.get("call") == call and r.get("request_sha256") == request_sha and r.get("status") == "ok"]
    if len(context) != 1 or len(response) != 1:
        raise ValueError("action request/context/successful response is not unique")
    payload = context[0].get("payload")
    payload_hash = hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()
    if payload_hash != request.get("payload_sha256"):
        raise ValueError("action payload bytes hash mismatch")
    summary = request.get("evidence_summary", {})
    facts = payload.get("observed_facts", [])
    if (not exact(facts, summary.get("observed_facts")) or sha(facts) != summary.get("observed_facts_sha256")
            or sha(facts) != audit.get("observed_facts_sha256")):
        raise ValueError("action observed catalogue hash mismatch")
    catalog = {r.get("fact_id"): r.get("value") for r in facts}
    if len(catalog) != len(facts):
        raise ValueError("ambiguous action fact catalogue")
    claims = action.get("evidence_claims", [])
    if (not isinstance(claims, list) or (facts and not claims)
            or len({r.get("fact_id") for r in claims}) != len(claims)
            or any(r.get("fact_id") not in catalog or not (
                math.isclose(r["value"], catalog[r["fact_id"]], rel_tol=0., abs_tol=1e-6)
                if finite(r.get("value")) and finite(catalog.get(r.get("fact_id")))
                else same(r.get("value"), catalog[r["fact_id"]])) for r in claims)):
        raise ValueError("action claims do not match delivered facts")
    raw = decoded_response(response[0].get("response"))
    raw_actions = raw.get("research_actions", []) if raw else []
    matches = [r for r in raw_actions if isinstance(r, dict) and r.get("tool") in TOOLS
               and exact(action_identity(r), action_identity(action))
               and exact(r.get("evidence_claims", []), claims)]
    if len(matches) != 1 or len(raw_actions) != 1:
        raise ValueError("accepted action is not the exact unique provider tool request")
    return {"call": call, "request_sha256": request_sha, "payload_sha256": payload_hash,
            "observed_facts_sha256": sha(facts), "claims_verified": len(claims),
            "response_text_sha256": hashlib.sha256(response[0]["response"].encode()).hexdigest()}


def _training(row):
    """Independently check atomic fit-count/coverage metadata, without arrays."""
    spec, meta = row["candidate"]["ensemble"], row.get("metadata") or {}
    members = spec["members"]; n = len(members)
    worker_spec = copy.deepcopy(spec)
    for member in worker_spec["members"]:
        member["recipe"].pop("feature_code", None)
    if meta.get("ensemble_recipe_sha256") != sha(worker_spec):
        raise ValueError("worker ensemble recipe hash differs from locked execution")
    learned = spec["method"] == "stack" or spec.get("weight_mode") == "oof"
    folds = meta.get("oof_fold_count")
    if (type(folds) is not int or (learned and not 2 <= folds <= spec.get("folds", 3))
            or (not learned and folds != 0)):
        raise ValueError("atomic OOF fold count invalid")
    expected = {"member_count": n, "actual_base_fits": n * (folds + 1), "actual_oof_base_fits": n * folds,
        "actual_full_base_fits": n, "actual_meta_fits": int(spec["method"] == "stack"),
        "actual_weight_optimizations": int(spec.get("weight_mode") == "oof"),
        "fit_capacity_complete": True, "partial_publication_allowed": False,
        "cooperative_deadline_reached": False, "oof_validation_labels_used_for_base_fit": False,
        "primary_validation_labels_used_for_fit": False, "method": spec["method"]}
    if any(not same(meta.get(k), v) for k, v in expected.items()):
        raise ValueError("atomic completion/count/no-validation-label contract mismatch")
    fit_rows = meta.get("base_fit_records", [])
    seen = set()
    plan = meta.get("oof_plan") or {}
    for fit in fit_rows:
        phase, index, fold = fit.get("phase"), fit.get("member_index"), fit.get("fold_index")
        identity = (phase, index, fold)
        if (identity in seen or type(index) is not int or not 0 <= index < n
                or fit.get("trial_id") != members[index]["trial_id"]
                or fit.get("family") != members[index]["recipe"]["family"]
                or fit.get("validation_labels_used") is not False or fit.get("fit_capacity_complete") is not True):
            raise ValueError("atomic base fit identity/completion mismatch")
        seen.add(identity)
        if phase == "oof":
            summary = [r for r in plan.get("fold_summaries", []) if r.get("fold_index") == fold]
            if len(summary) != 1 or fit.get("split_hash") != summary[0].get("split_hash"):
                raise ValueError("OOF base fit split identity mismatch")
            if fit.get("training_rows") != summary[0].get("train_rows") or fit.get("validation_rows") != summary[0].get("valid_rows"):
                raise ValueError("OOF base fit row counts mismatch")
        elif phase != "full_base" or fold is not None or fit.get("training_rows") != meta.get("training_input_rows"):
            raise ValueError("full base fit is not on all supplied training rows")
    wanted = {("full_base", i, None) for i in range(n)} | {("oof", i, f) for i in range(n) for f in range(folds)}
    if seen != wanted or len(fit_rows) != n * (folds + 1):
        raise ValueError("atomic base fit grid incomplete")
    if learned:
        covered, uncovered = plan.get("covered_indices", []), plan.get("uncovered_indices", [])
        rows = meta.get("training_input_rows")
        if (type(rows) is not int or rows < 1 or plan.get("n_rows") != rows
                or any(type(v) is not int for v in covered + uncovered)
                or len(set(covered + uncovered)) != rows or set(covered + uncovered) != set(range(rows))
                or plan.get("created_folds") != folds or plan.get("available") is not True
                or plan.get("plan_hash") != sha({k: v for k, v in plan.items() if k != "plan_hash"})
                or meta.get("oof_plan_hash") != plan.get("plan_hash")
                or not same(meta.get("oof_coverage_fraction"), len(covered) / rows)
                or meta.get("oof_rows") != len(covered)
                or meta.get("oof_complete") is not (not uncovered)
                or (uncovered and meta.get("oof_temporal_conditional") is not True)):
            raise ValueError("OOF covered-only metadata inconsistent")
        if (any(r.get("group_overlap") != 0 for r in plan.get("fold_summaries", []))
                or sum(r.get("valid_rows", 0) for r in plan.get("fold_summaries", [])) != len(covered)):
            raise ValueError("OOF group/disjoint coverage metadata inconsistent")
        if spec["method"] == "stack" and meta.get("meta_training_rows") != len(covered):
            raise ValueError("meta training rows differ from covered OOF")
        if spec.get("weight_mode") == "oof":
            weights = meta.get("learned_weights")
            if (meta.get("weight_training_rows") != len(covered)
                    or meta.get("oof_fit_score_scope") != "adaptive_training_oof_not_independent_validation"
                    or not finite(meta.get("oof_fit_score")) or not isinstance(weights, list) or len(weights) != n
                    or any(not finite(w) or w < 0 for w in weights) or not same(sum(weights), 1.)):
                raise ValueError("OOF weight fitting scope/weights invalid")
    return {k: meta.get(k) for k in ("method", "weight_mode", "actual_base_fits", "actual_oof_base_fits",
        "actual_full_base_fits", "actual_meta_fits", "actual_weight_optimizations", "oof_fold_count",
        "oof_coverage_fraction", "oof_complete", "oof_temporal_conditional", "oof_rows", "meta_training_rows",
        "weight_training_rows", "learned_weights", "initial_weights", "oof_fit_score", "oof_fit_score_scope",
        "training_input_rows", "fit_capacity_complete", "total_seconds")}


def _fact(record, field):
    if field in {"status", "score", "utility"}:
        return record.get(field, MISSING)
    if not field.startswith("ensemble_inspection."):
        return MISSING
    bits = field.split(".")[1:]; value = record.get("ensemble_inspection", {})
    if len(bits) == 1:
        return value.get(bits[0], MISSING)
    if len(bits) == 3 and bits[0] in {"member", "pair"} and bits[1].isdigit():
        rows = value.get("individual_scores" if bits[0] == "member" else "pairwise_correlations", [])
        return rows[int(bits[1])].get(bits[2], MISSING) if int(bits[1]) < len(rows) else MISSING
    return MISSING


def audit_run(work):
    source = Evidence(work); errors = []
    trials = source.read("trials.json", []); results = source.read("research_results.json", [])
    events = source.read("llm_events.jsonl", []); journal = source.read("events.jsonl", [])
    report = source.read("report.json", {}); selection = source.read("selection.json", {})
    publication = source.read("submission_state.json", {}); refits = source.read("refits.json", [])
    final_review = source.read("llm_final_review.json", {})
    trial_map = _index(trials, "trial", errors); result_map = _index(results, "research", errors)
    requests = [r for r in events if r.get("event") == "request"]
    contexts = [r for r in events if r.get("event") == "request_context"]
    responses = [r for r in events if r.get("event") == "response"]
    accepted = []; raw_counts = Counter(); accepted_index = {}
    for response in responses:
        raw = decoded_response(response.get("response"))
        for action in raw.get("research_actions", []) if raw else []:
            if isinstance(action, dict) and action.get("tool") in TOOLS:
                raw_counts[action["tool"]] += 1
    for index, event in enumerate(events):
        if event.get("event") != "research_action_proposed" or event.get("action", {}).get("tool") not in TOOLS:
            continue
        action = event["action"]
        try:
            proof = _request_proof(action, requests, contexts, responses)
            ids = action.get("member_ids", [])
            if not 2 <= len(ids) <= 5 or len(set(ids)) != len(ids):
                raise ValueError("invalid member reference count")
            for identifier in ids:
                _member_source(identifier, trial_map)
            key = (proof["call"], sha(action_identity(action)))
            if key in accepted_index:
                raise ValueError("duplicate accepted action identity")
            accepted_index[key] = (action, proof)
            accepted.append({"tool": action["tool"], "member_ids": ids, "event_index": index,
                             "action_sha256": sha(action_identity(action)), **proof})
        except (ValueError, KeyError, TypeError) as exc:
            errors.append({"reason": "ensemble_action_provenance", "event_index": index, "detail": str(exc)})
    verified_results = []; compilations = []; inspections = []
    for result in results:
        if result.get("tool") not in TOOLS:
            continue
        identifier = result.get("trial_id")
        try:
            action = result.get("action", {})
            if result.get("tool") != action.get("tool"):
                raise ValueError("result action/tool mismatch")
            audit = result.get("evidence_audit") or {}
            accepted_action, proof = accepted_index[(audit.get("call"), sha(action_identity(action)))]
            if not exact(audit, accepted_action.get("evidence_audit")) or result.get("initiator") != "llm":
                raise ValueError("result initiator is not its verified LLM action")
            if result.get("cached_from"):
                old = result_map.get(result["cached_from"])
                if (old is None or result["cached_from"] not in verified_results
                        or any(not exact(result.get(k), old.get(k)) for k in (
                            "action", "tool", "status", "ensemble_inspection", "ensemble_proposal", "evidence_audit"))):
                    raise ValueError("cached new-tool result differs from verified source")
            if (result.get("new_training_performed") is not False and not (
                    result.get("status") in {"error", "unavailable"}
                    and result.get("new_training_performed") is None)):
                raise ValueError("compilation/inspection cannot claim model training")
            if result["tool"] == "inspect_ensemble" and result.get("status") == "ok":
                info = result.get("ensemble_inspection", {})
                ids = action["member_ids"]; members = [_member_source(i, trial_map) for i in ids]
                weights = normalized_weights(action.get("weights", [1.] * len(ids)))
                if (info.get("member_ids") != ids or not all(same(a, b) for a, b in zip(info.get("weights", []), weights))
                        or len(info.get("weights", [])) != len(weights)
                        or info.get("scope") != "primary_validation" or info.get("independent_confirmation") is not False
                        or info.get("oof") is not False or info.get("new_training") is not False
                        or info.get("weight_optimization") is not False or result.get("model_training_performed") is not False
                        or len({r.get("split_hash") for r in members}) != 1
                        or info.get("split_hash") != members[0].get("split_hash")
                        or len(info.get("individual_scores", [])) != len(ids)):
                    raise ValueError("inspection scope, split or membership differs")
                for observed, member in zip(info["individual_scores"], members):
                    if observed.get("trial_id") != member["trial_id"] or not same(observed.get("score"), member.get("score")):
                        raise ValueError("inspection member score differs")
                sign = -1 if info.get("metric") in MINIMIZE else 1
                best = max(members, key=lambda r: sign * r["score"])
                if (not finite(info.get("blend_score")) or info.get("best_member_trial_id") != best["trial_id"]
                        or not same(info.get("best_member_score"), best["score"])
                        or not same(info.get("utility_delta_vs_best"), sign * (info["blend_score"] - best["score"]))):
                    raise ValueError("inspection best-member arithmetic differs")
                pairs = info.get("pairwise_correlations", [])
                expected_pairs = {(ids[i], ids[j]) for i in range(len(ids)) for j in range(i + 1, len(ids))}
                if len(pairs) != len(expected_pairs) or {(p.get("left_trial_id"), p.get("right_trial_id")) for p in pairs} != expected_pairs:
                    raise ValueError("inspection pair identities differ")
                for pair in pairs:
                    value = pair.get("correlation")
                    if not ((pair.get("defined") is False and value is None) or
                            (pair.get("defined") is True and finite(value) and -1 <= value <= 1)):
                        raise ValueError("invalid reported correlation")
                inspections.append({"trial_id": identifier, **{k: info.get(k) for k in (
                    "member_ids", "weights", "blend_score", "best_member_score", "utility_delta_vs_best", "split_hash")},
                    "scope": "cached_primary_predictions_only", "initiating_call": proof["call"]})
            elif result["tool"] != "inspect_ensemble" and result.get("status") == "compiled":
                proposed = result.get("ensemble_proposal", {})
                if (set(proposed.get("member_ids", [])) != set(action["member_ids"])
                        or proposed.get("method") != ("stack" if result["tool"] == "propose_stack" else "blend")
                        or proposed.get("requires_primary_and_secondary_validation") is not True
                        or proposed.get("publication_authorized") is not False):
                    raise ValueError("compilation authorization/scope differs")
                compilations.append({"trial_id": identifier, "tool": result["tool"], "member_ids": proposed["member_ids"],
                    "initiating_call": proof["call"], "request_sha256": proof["request_sha256"], "action": action_identity(action)})
            elif result.get("status") not in {"unavailable", "error"}:
                raise ValueError("unsupported new-tool outcome")
            elif (result.get("score") is not None or result.get("utility") is not None
                    or result.get("ensemble_inspection") or result.get("model_training_performed") is True):
                raise ValueError("failed inspection cannot claim measured success or training")
            verified_results.append(identifier)
        except (ValueError, KeyError, TypeError) as exc:
            errors.append({"reason": "ensemble_result_integrity", "trial_id": identifier, "detail": str(exc)})

    verified_facts = []; verified_training_facts = []
    for request in requests:
        summary = request.get("evidence_summary", {})
        matching = [c for c in contexts if c.get("call") == request.get("call")
                    and c.get("payload_sha256") == request.get("payload_sha256")]
        if len(matching) != 1:
            if any("ensemble_training." in f.get("fact_id", "") or
                   (result_map.get(f.get("fact_id", "").partition(":")[0], {}).get("tool") in TOOLS)
                   for f in summary.get("observed_facts", [])):
                errors.append({"reason": "ensemble_fact_context_missing_or_ambiguous", "call": request.get("call")})
            continue  # Legacy auditor retains its own non-ensemble errors.
        payload = matching[0].get("payload", {})
        payload_ok = (hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest() == request.get("payload_sha256")
                      and exact(payload.get("observed_facts", []), summary.get("observed_facts", [])))
        visible = {r.get("trial_id"): r for r in payload.get("research_results", [])}
        summary_visible = {r.get("trial_id"): r for r in summary.get("research_result_evidence", [])}
        for fact in summary.get("observed_facts", []):
            identifier, _, field = fact.get("fact_id", "").partition(":")
            if field.startswith("ensemble_training."):
                row = trial_map.get(identifier, {})
                key = field.split(".", 1)[1]
                expected = (row.get("metadata") or {}).get(key, MISSING)
                records = []
                for name in ("evidence", "recent_experiments", "parents", "research_results"):
                    records.extend(payload.get(name, []) if isinstance(payload.get(name), list) else [])
                records.extend(payload[name] for name in ("measured_parent", "latest_execution_failure")
                               if isinstance(payload.get(name), dict))
                delivered = [r["ensemble_training"][key] for r in records if r.get("trial_id") == identifier
                    and isinstance(r.get("ensemble_training"), dict) and key in r["ensemble_training"]]
                if (payload_ok and row.get("candidate", {}).get("family") == "llm_ensemble"
                        and expected is not MISSING and delivered and same(fact.get("value"), expected)
                        and all(same(v, expected) for v in delivered)
                        and sha(summary.get("observed_facts", [])) == summary.get("observed_facts_sha256")):
                    verified_training_facts.append({"call": request.get("call"), "fact_id": fact["fact_id"]})
                else:
                    errors.append({"reason": "ensemble_training_fact_mismatch", "call": request.get("call"), "fact_id": fact.get("fact_id")})
                continue
            saved = result_map.get(identifier, {})
            if saved.get("tool") not in TOOLS:
                continue
            expected = _fact(saved, field)
            views = [_fact(visible.get(identifier, {}), field), _fact(summary_visible.get(identifier, {}), field)]
            if (payload_ok and identifier in verified_results and expected is not MISSING
                    and all(v is not MISSING and same(v, expected) for v in views)
                    and same(fact.get("value"), expected) and sha(summary.get("observed_facts", [])) == summary.get("observed_facts_sha256")):
                verified_facts.append({"call": request.get("call"), "fact_id": fact["fact_id"]})
            else:
                errors.append({"reason": "ensemble_visible_fact_mismatch", "call": request.get("call"), "fact_id": fact.get("fact_id")})

    atomic = []; physical = []; verified_candidates = []
    fits = []
    for path in sorted((source.work / "research_fits").glob("*/evidence.json")):
        fits.append(source.read(str(path.relative_to(source.work)), {}))
    for row in trials + fits + refits:
        candidate = row.get("candidate", {})
        if candidate.get("family") != "llm_ensemble":
            continue
        identifier = row.get("trial_id"); spec = candidate.get("ensemble", {})
        try:
            ids = [m["trial_id"] for m in spec["members"]]
            if not 2 <= len(ids) <= 5 or len(set(ids)) != len(ids) or [candidate.get("parent_id"), *candidate.get("reference_ids", [])] != ids:
                raise ValueError("atomic recipe ancestry/member identities disagree")
            for member in spec["members"]:
                _locked_member(member, trial_map)
            audit = candidate.get("evidence_audit") or {}
            matches = [r for r in compilations if r["initiating_call"] == audit.get("call")
                       and r["request_sha256"] == audit.get("request_sha256") and set(r["member_ids"]) == set(ids)
                       and r["action"]["tool"] == ("propose_stack" if spec.get("method") == "stack" else "propose_blend")]
            if len(matches) != 1 or candidate.get("origin") != "llm":
                raise ValueError("atomic recipe lacks exact compiled LLM action")
            action = matches[0]["action"]
            if spec.get("method") == "blend":
                action_weights = dict(zip(action["member_ids"], normalized_weights(action["weights"])))
                if (len(spec.get("weights", [])) != len(ids) or any(not same(w, action_weights[i]) for i, w in zip(ids, spec["weights"]))
                        or spec.get("weight_mode", "fixed") != action.get("weight_mode", "fixed")):
                    raise ValueError("atomic blend differs from requested weights/mode")
            elif not exact(spec.get("meta"), action.get("meta")):
                raise ValueError("atomic meta estimator differs from requested parameters")
            if (spec["method"] == "stack" or spec.get("weight_mode") == "oof") and spec.get("folds", 3) != action.get("folds", 3):
                raise ValueError("atomic OOF folds differ from request")
            training = _training(row) if row.get("status") == "ok" else None
            verified_candidates.append(identifier)
            if training:
                physical.append({"trial_id": identifier, "purpose": row.get("purpose", "primary_search"), **training})
            if row in trials:
                members = [trial_map[i] for i in ids]
                comparable = len({r.get("split_hash") for r in [row] + members}) == 1 and finite(row.get("utility")) and all(finite(r.get("utility")) for r in members)
                best = max(members, key=lambda r: r.get("utility", -math.inf))
                atomic.append({"trial_id": identifier, "status": row.get("status"), "method": spec["method"],
                    "weight_mode": spec.get("weight_mode", "fixed") if spec["method"] == "blend" else None,
                    "member_ids": ids, "compiled_result_id": matches[0]["trial_id"], "proposal_call": audit.get("call"),
                    "score": row.get("score"), "utility": row.get("utility"), "split_hash": row.get("split_hash"),
                    "best_source_member_id": best["trial_id"], "best_source_member_score": best.get("score"),
                    "same_primary_split": comparable, "utility_delta_vs_best_source_member": row["utility"] - best["utility"] if comparable else None,
                    "comparison_scope": "adaptive_same_primary_split; locked iteration retraining disables early stopping; not isolated/causal gain",
                    "elapsed_seconds": row.get("elapsed_seconds"), "training": training})
        except (ValueError, KeyError, TypeError) as exc:
            errors.append({"reason": "atomic_recipe_integrity", "trial_id": identifier, "detail": str(exc)})

    # An ancestry label is structural, never a claim that inherited call IDs
    # establish when a builtin descendant was actually executed.
    atomic_ids = {r["trial_id"] for r in atomic}
    def ancestry(identifier):
        pending, seen = [identifier], set()
        while pending:
            key = pending.pop()
            if key in seen:
                continue
            seen.add(key); c = trial_map.get(key, {}).get("candidate", {})
            pending.extend(v for v in [c.get("parent_id"), *c.get("reference_ids", [])] if v)
        return sorted(seen & atomic_ids)
    selected = [{"trial_id": m.get("trial_id"), "weight": m.get("weight"),
        "direct_atomic_ensemble": m.get("trial_id") in atomic_ids,
        "atomic_ensemble_ancestor_ids": ancestry(m.get("trial_id")), "full_data_refit": m.get("full_data_refit")}
        for m in publication.get("members", selection.get("members", []))]
    selected_weights = {"direct_atomic": sum(m["weight"] for m in selected if m["direct_atomic_ensemble"] and finite(m["weight"])),
        "any_atomic_ancestry": sum(m["weight"] for m in selected if m["atomic_ensemble_ancestor_ids"] and finite(m["weight"]))}
    secondary = []
    for result in results:
        action = result.get("action", {})
        if action.get("trial_id") in atomic_ids:
            audit = (result.get("diagnostics") or {}).get("validation_audit", {})
            secondary.append({"trial_id": result.get("trial_id"), "candidate_trial_id": action.get("trial_id"),
                "tool": result.get("tool"), "initiator": result.get("initiator"), "status": result.get("status"),
                "actual_model_fits": result.get("actual_model_fits", 0), "reused_model_fits": result.get("reused_model_fits", 0),
                "cached_from": result.get("cached_from"), "paired_folds": audit.get("paired_folds"),
                "mean_utility_gain": audit.get("mean_utility_gain"), "min_utility_gain": audit.get("min_utility_gain"),
                "missing_or_failed_folds": audit.get("missing_or_failed_folds"),
                "scope": "adaptive secondary diagnostics; legacy arithmetic/fit audit retained"})
    rejections = []
    for index, event in enumerate(events):
        if event.get("event") != "proposal_rejection_feedback":
            continue
        delivered = []
        record_id = event.get("record_id")
        for next_index in range(index + 1, len(events)):
            later = events[next_index]
            if later.get("event") != "request_context":
                continue
            # Only records actually present on the wire; never infer from
            # available-on-disk or recursively search arbitrary quoted text.
            payload = later.get("payload", {})
            rows = list(payload.get("recent_proposal_rejections", []))
            if isinstance(payload.get("proposal_rejection_feedback"), dict):
                rows += payload["proposal_rejection_feedback"].get("recent", [])
            if record_id and any(r.get("record_id") == record_id for r in rows if isinstance(r, dict)):
                delivered.append(later.get("call"))
        rejections.append({k: event.get(k) for k in ("record_id", "stage", "reason", "proposal_call", "request_sha256", "parent_id", "fingerprint")}
            | {"later_delivered_calls": delivered, "execution_chronology": "event_order_only; no inference from inherited proposal_call"})
    later_feedback = []
    for result in results:
        if result.get("trial_id") not in verified_results and (result.get("action") or {}).get("trial_id") not in atomic_ids:
            continue
        identifier = result.get("trial_id")
        for event in requests:
            summary = event.get("evidence_summary", {})
            rows = summary.get("research_result_evidence", [])
            if any(r.get("trial_id") == identifier for r in rows):
                later_feedback.append({"result_id": identifier, "call": event.get("call"), "purpose": event.get("purpose"),
                    "verified_fact_ids": [r["fact_id"] for r in verified_facts if r["call"] == event.get("call") and r["fact_id"].startswith(identifier + ":")],
                    "successful_parsed_response": any(r.get("call") == event.get("call") and r.get("status") == "ok" for r in responses),
                    "later_accepted_ensemble_action": [r["tool"] for r in accepted if r["call"] == event.get("call")]})
    physical_counts = {}
    for purpose in sorted({r["purpose"] for r in physical}):
        rows = [r for r in physical if r["purpose"] == purpose]
        physical_counts[purpose] = {"atomic_worker_fits": len(rows), **{k: sum(r[k] for r in rows) for k in (
            "actual_base_fits", "actual_oof_base_fits", "actual_full_base_fits", "actual_meta_fits", "actual_weight_optimizations")}}
    guard = selection.get("selection_guard", (report.get("selection") or {}).get("selection_guard", {}))
    result = {"schema_version": 1, "scope": "saved inner evidence only; no data/model/prediction/evaluator reads",
        "auditor_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_hashes": source.hashes, "completed_event_observed": any(r.get("event") == "finished" for r in journal),
        "counts": {"raw_tool_requests": dict(raw_counts), "verified_accepted_actions": dict(Counter(r["tool"] for r in accepted)),
            "provider_requests": len(requests), "parsed_successful_responses": sum(r.get("status") == "ok" for r in responses),
            "compiled_atomic_proposals": len(compilations), "primary_atomic_attempts": len(atomic),
            "successful_primary_atomic_recipes": sum(r["status"] == "ok" for r in atomic)},
        "accepted_actions": accepted, "compiled_proposals": compilations, "cached_inspections": inspections,
        "atomic_primary_trials": atomic, "physical_fit_counts_by_purpose": physical_counts, "atomic_fit_metadata": physical,
        "secondary_checks": secondary, "confirmation": {k: guard.get(k) for k in (
            "kind", "baseline_members", "proposal_members", "baseline_search_score", "proposal_search_score", "decision",
            "confirmation_used_for_search", "baseline_scope", "eligible_trial_ids", "excluded_llm_candidates")},
        "final_selection": {"members": selected, "atomic_weights": selected_weights,
            "publication_source": publication.get("source"), "full_refit_complete": publication.get("full_refit_complete"),
            "final_review_status": final_review.get("status")},
        "rejections": rejections, "research_feedback_delivery": later_feedback,
        "verified_new_tool_result_ids": verified_results, "verified_new_tool_facts": verified_facts,
        "verified_ensemble_training_facts": verified_training_facts,
        "verified_atomic_trial_ids": verified_candidates,
        "integrity": {"passed": not errors, "errors": errors},
        "limitations": ["Worker fit/OOF scope is verified from saved metadata, not rerun from private arrays.",
            "Inspection blend/correlation arithmetic uses saved outcomes; predictions are not independently recomputed.",
            "Positive citations, successful training and selection are different outcomes; none proves a quality gain.",
            "Member-source scores use the same primary split but locked-count/no-early-stopping base retraining may differ.",
            "No outer counterfactual is computed. Release-vs-release comparison is not an isolated causal tool ablation.",
            "Failed worker internal partial fits may be unknown; completed metadata counts are not a total CPU cost."]}
    try:
        from audit_v27_failure_feedback import verify_failure_feedback
    except ImportError:
        result["verified_atomic_failure_feedback"] = []
    else:
        result["verified_atomic_failure_feedback"] = verify_failure_feedback(trials, events)
        result["failure_verifier_sha256"] = hashlib.sha256(Path(__file__).with_name("audit_v27_failure_feedback.py").read_bytes()).hexdigest()
    return result


def supplement_frozen_audit(frozen_audit, ensemble_audit):
    """Return a copy; preserve raw failures and waive only proved schema gaps."""
    result = copy.deepcopy(frozen_audit)
    result["raw_frozen_audit"] = copy.deepcopy(frozen_audit)
    result["ensemble_audit"] = copy.deepcopy(ensemble_audit)
    applied = []
    if ensemble_audit.get("integrity", {}).get("passed") is True:
        ids = set(ensemble_audit.get("verified_new_tool_result_ids", []))
        facts = {(r["call"], r["fact_id"]) for r in ensemble_audit.get("verified_new_tool_facts", [])}
        research = result.get("research_audit", {})
        remaining = []
        for error in research.get("errors", []):
            permitted = ((error.get("reason") in {"unknown_recipe_trial", "unsupported_research_tool"}
                          and set(error) <= {"reason", "trial_id"} and error.get("trial_id") in ids)
                         or (error.get("reason") == "research_fact_source_mismatch"
                             and set(error) <= {"reason", "call", "fact_id"}
                             and (error.get("call"), error.get("fact_id")) in facts))
            (applied if permitted else remaining).append(copy.deepcopy(error))
        research["errors"] = remaining
        # A false gate without an enumerated error is never silently repaired.
        if applied:
            research["passed"] = not remaining
            research["verified_result_ids"] = sorted(set(research.get("verified_result_ids", [])) | ids)
            research["verified_visible_facts"] = research.get("verified_visible_facts", []) + [r for r in ensemble_audit.get("verified_new_tool_facts", []) if r not in research.get("verified_visible_facts", [])]
        result.setdefault("checks", {})["research_evidence_integrity"] = research.get("passed") is True
        llm = result.get("llm_audit", {})
        proofs = ensemble_audit.get("verified_atomic_failure_feedback", [])
        valid_atomic = set(ensemble_audit.get("verified_atomic_trial_ids", []))
        corrected = [e for e in llm.get("feedback_mismatches", []) if e in proofs and e.get("trial_id") in valid_atomic]
        if corrected:
            llm["feedback_mismatches"] = [e for e in llm.get("feedback_mismatches", []) if e not in corrected]
            delivered = set(llm.get("execution_failure_feedback_trial_ids", [])) | {e["trial_id"] for e in corrected}
            llm["execution_failure_feedback_trial_ids"] = sorted(delivered)
            eligible = set(llm.get("prior_failed_trials_eligible_for_feedback", []))
            gates = llm.get("gates", {})
            gates["feedback_outcomes_match_trials"] = not llm["feedback_mismatches"]
            gates["prior_execution_failure_feedback_when_applicable"] = not eligible or bool(eligible & delivered)
            llm["passed"] = bool(gates) and all(value is True for value in gates.values())
            result.setdefault("checks", {})["llm_evidence_integrity"] = llm["passed"]
            applied.extend({"audit": "llm_feedback", **e} for e in corrected)
    result.setdefault("checks", {})["v27_atomic_ensemble_evidence"] = ensemble_audit.get("integrity", {}).get("passed") is True
    result["ensemble_schema_supplement"] = {"removed_exact_errors": applied,
        "scope": "new tool schema compatibility only; raw audit unchanged under raw_frozen_audit",
        "quality_or_selection_required": False}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path); parser.add_argument("--output", type=Path)
    args = parser.parse_args(); result = audit_run(args.work)
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(text + "\n")
    else:
        print(text)
    return 0 if result["integrity"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
