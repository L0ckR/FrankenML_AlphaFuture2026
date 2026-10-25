"""Prepare offline; explicitly run 12 no-retry OpenRouter calls in a test system.

The model package is unmodified. Only transport is research-specific. No model
fits, tools, coder followups, external labels, credential files or raw envelopes
are used. The key is read from an environment variable only by `run`.
"""
from __future__ import annotations
import argparse
import asyncio
import copy
import datetime
import hashlib
import json
import math
import os
import re
import statistics
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from unittest.mock import patch

MODEL = "qwen/qwen3.8-27b"
BASE_URL = "https://openrouter.ai/api/v1"
ARCHIVE_SHA = "cd505d5f49312aecacb42e94b33d4a73ddede34839b9289425aaa90b66cfa197"
CASES = [
    ("classification_initial", "v41_rev3_three_hour_20261024", "v41", "original_classification_shift", 1),
    ("winsorize_defaults_failure_context", "v41_rev3_three_hour_20261024", "v41", "original_classification_shift", 5),
    ("temporal_t008_failure_context", "v41_rev2_three_hour_20261024", "v41", "original_regression", 4),
    ("long_measured_history_ensemble", "v40_three_hour_20261024", "v40", "original_regression", 31),
    ("classification_tool_context", "v40_three_hour_20261024", "v40", "original_classification_shift", 13),
    ("regression_temporal_context", "v40_three_hour_20261024", "v40", "original_regression", 7),
]
PLANNER_ENV = {"OPENAI_MODEL": MODEL, "OPENAI_BASE_URL": BASE_URL,
    "OPENAI_API_KEY": "", "FRANKEN_LLM_WIRE_POLICY": "baseline",
    "FRANKEN_LLM_TOOLKIT": "1", "FRANKEN_LLM_THINKING": "default",
    "FRANKEN_BUDGET_MODE": "time", "FRANKEN_LLM_FEATURES": "1"}

def canonical(v):
    return json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)

def digest(v):
    return hashlib.sha256(canonical(v).encode()).hexdigest()

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def dump(p, v):
    with Path(p).open("x", encoding="utf-8") as f:
        json.dump(v, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def reference(p, root=None):
    p = Path(p).resolve()
    return {"path": str(p.relative_to(root)) if root else str(p), "sha256": sha(p)}

def complete_jsonl(path):
    raw = Path(path).read_bytes()
    lines = raw.splitlines(keepends=True)
    return [json.loads(line) for line in lines if line.endswith(b"\n") and line.strip()]

def capture_case(repo, config):
    name, series, arm, task, call = config
    base = repo / "experiments" / series / "comparison_three_hour/runs/s20261028" / arm / task / "task/frankenml_runs"
    logs = list(base.glob("*/llm_events.jsonl"))
    if len(logs) != 1:
        raise ValueError("Expected exactly one saved source run")
    log = logs[0]
    rows = complete_jsonl(log)
    captures = [r for r in rows if r.get("event") == "request_context" and r.get("call") == call]
    if len(captures) != 1:
        raise ValueError("Saved context is ambiguous")
    captured = captures[0]
    payload = captured["payload"]
    events, trials, profile = [log.parent / x for x in ("events.jsonl", "trials.json", "profile.json")]
    finished = {r["trial_id"]: r["wall_time"] for r in complete_jsonl(events)
                if r.get("event") in {"trial_complete", "trial_failed"}}
    history = [r for r in json.loads(trials.read_text())
               if r.get("trial_id") in finished and finished[r["trial_id"]] < captured["time"]]
    if not history:
        raise ValueError("Saved pre-request history is empty")
    parents = [copy.deepcopy(r) for r in history if r["trial_id"] in payload.get("parent_ids", [])
               and r.get("candidate", {}).get("family") != "llm_ensemble"]
    context = copy.deepcopy(payload["budget"])
    context["llm_budget"] = copy.deepcopy(payload.get("llm_budget", {}))
    context["research_results"] = copy.deepcopy(payload.get("research_results", []))
    if "search_state" in payload:
        context["search_state"] = copy.deepcopy(payload["search_state"])
    return {"id": name, "task": payload["task"], "profile": json.loads(profile.read_text()),
        "history": history, "parents": parents, "context": context,
        "allowance": float(payload.get("llm_time_allowance_seconds", 9000)),
        "recent_proposal_rejections": copy.deepcopy(payload.get("recent_proposal_rejections", [])),
        "source": {"files": [reference(p) for p in (log, events, trials, profile)], "call": call,
            "captured_time": captured["time"], "captured_payload_sha256": captured.get("payload_sha256"),
            "all_history_completed_before_request": True},
        "limitations": "Actual saved metadata rebuilt through exact rev8 Planner; not an unchanged historical prompt. No data files or predictions were read."}

def load_source(bundle):
    source = (bundle / "production_source").resolve()
    for name, module in list(sys.modules.items()):
        if name.startswith("frankenml_") and getattr(module, "__file__", None):
            if Path(module.__file__).resolve().parent != source:
                raise RuntimeError("Production module already loaded from another source")
    sys.path.insert(0, str(source))

def planner_generator(case):
    from frankenml_llm import Planner
    # Local logging is suppressed; all exported decisions use explicit receipts.
    # No key, provider client, tool execution or fit is created here.
    with patch.dict(os.environ, PLANNER_ENV, clear=True):
        planner = Planner(case["task"], Path(tempfile.gettempdir()) / "qwen38-offline-planner",
            time.monotonic() + 10800, enabled=False, loop="adaptive", budget_mode="time")
        planner._log = lambda *args, **kwargs: None
        planner._recent_proposal_rejections = copy.deepcopy(case["recent_proposal_rejections"])
        planner._proposal_rejection_ids = [r["record_id"] for r in planner._recent_proposal_rejections if r.get("record_id")]
        gen = planner._propose_steps(case["profile"], case["history"], case["parents"],
                                     case["allowance"], case["context"])
        spec = next(gen)
        payload = json.loads(spec.payload_json)
        # The real chat driver refreshes only its measured budget immediately
        # before transport, after the role payload has been bounded.
        if "llm_budget" in payload:
            payload = {**payload, "llm_budget": planner.budget_status()}
        from frankenml_context_budget import ContextBudget
        policy = ContextBudget.from_env()
        content = planner._redact(message_content(payload))
        measured = policy.assess(spec.system, content)
        if not measured["fits"] or (policy.explicit_char_cap is not None and len(content) > policy.explicit_char_cap):
            gen.close()
            raise ValueError("Exact final production messages exceed context cap")
        payload = json.loads(content)
    return planner, gen, {"system": spec.system, "payload": payload}

def message_content(payload):
    return json.dumps(payload, ensure_ascii=False, default=str, separators=(",", ":"))

def schedule(case_ids):
    return [{"index": 2 * i + j, "case": name, "effort": effort}
            for i, name in enumerate(case_ids)
            for j, effort in enumerate(("low", "medium") if i % 2 == 0 else ("medium", "low"))]

def request_body(messages, effort, provider):
    if effort not in {"low", "medium"} or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,159}", provider):
        raise ValueError("Invalid fixed effort or provider endpoint slug")
    return {"model": MODEL, "messages": [
        {"role": "system", "content": messages["system"]},
        {"role": "user", "content": message_content(messages["payload"])}],
        "max_tokens": 8192, "response_format": {"type": "json_object"},
        "reasoning": {"enabled": True, "effort": effort, "exclude": True},
        "provider": {"order": [provider], "only": [provider], "allow_fallbacks": False, "require_parameters": True}}

def safe_response(raw):
    from frankenml_providers import visible_text
    if not isinstance(raw, dict):
        raise ValueError("Response must be an object")
    choices = raw.get("choices") or []
    choice = choices[0] if choices and isinstance(choices[0], dict) else {}
    message = choice.get("message") or {}
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, list):
        content = "\n".join(x["text"] for x in content if isinstance(x, dict)
                            and x.get("type") in {"text", "output_text"} and isinstance(x.get("text"), str))
    content = visible_text(content) if isinstance(content, str) else ""
    usage = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}
    details = usage.get("completion_tokens_details") or {}
    prompt_details = usage.get("prompt_tokens_details") or {}
    numeric = lambda x: x if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0 else None
    identifier = lambda x: x if isinstance(x, str) and re.fullmatch(r"[A-Za-z0-9 ._:/-]{1,180}", x) else None
    result = {"visible_response": content, "finish_reason": identifier(choice.get("finish_reason")),
        "response_model": identifier(raw.get("model")), "response_provider": identifier(raw.get("provider")),
        "response_id": identifier(raw.get("id")), "prompt_tokens": numeric(usage.get("prompt_tokens")),
        "completion_tokens": numeric(usage.get("completion_tokens")),
        "reasoning_tokens": numeric(details.get("reasoning_tokens")) if isinstance(details, dict) else None,
        "cached_prompt_tokens": numeric(prompt_details.get("cached_tokens")) if isinstance(prompt_details, dict) else None,
        "cost": numeric(usage.get("cost")), "first_token_seconds": None,
        "first_token_timing_status": "unavailable_nonstreaming", "reasoning_content_saved": False}
    completion, reasoning = result["completion_tokens"], result["reasoning_tokens"]
    valid = (isinstance(completion, int) and isinstance(reasoning, int) and completion >= reasoning >= 0)
    result["visible_tokens_derived"] = completion - reasoning if valid else None
    result["visible_token_derivation_valid"] = valid
    result["model_route_verified"] = result["response_model"] == MODEL
    return result

def redact_secret(value, secret):
    if isinstance(value, str):
        return value.replace(secret, "[REDACTED]") if secret else value
    if isinstance(value, list):
        return [redact_secret(x, secret) for x in value]
    if isinstance(value, dict):
        return {redact_secret(k, secret): redact_secret(v, secret) for k, v in value.items()}
    return value

def validate_visible(case, frozen_messages, visible, request_sha):
    from frankenml_llm import _extract_json, validate_planner_envelope, request_evidence_summary
    from frankenml_search import ExperimentGraph
    from frankenml_context import RECIPE_KEYS
    planner, gen, current = planner_generator(case)
    if current != frozen_messages:
        gen.close()
        raise ValueError("Frozen production messages changed")
    prior = set(planner._proposal_rejection_ids)
    try:
        obj = _extract_json(visible)
        validate_planner_envelope(obj)
        factsha = request_evidence_summary(current["payload"])["observed_facts_sha256"]
        planner._last_successful_request = {"call": 1, "request_sha256": request_sha, "observed_facts_sha256": factsha}
        additional = None
        try:
            more = gen.send(obj)
            additional = more.purpose
            accepted = []
        except StopIteration as done:
            accepted = done.value or []
        actions = planner.pending_research_actions
        rejections = [x for x in planner._recent_proposal_rejections if x.get("record_id") not in prior]
        audits = [x.get("evidence_audit", {}) for x in accepted + actions]
        citations = bool(audits) and all(x.get("passed") is True and x.get("request_sha256") == request_sha
            and x.get("observed_facts_sha256") == factsha for x in audits)
        graph = ExperimentGraph(case["task"]["task_type"], case["task"]["metric"], "portfolio", 20261028,
            llm_loop="adaptive", task_metadata=case["task"].get("task_metadata", {}))
        actual = [graph.semantic_fingerprint(x) for x in accepted]
        pending = {x["semantic_fingerprint"] for x in case["context"].get("remaining_builtin_recipes", []) if x.get("semantic_fingerprint")}
        measured = {graph.semantic_fingerprint(x["candidate"]) for x in case["history"]
                    if x.get("status") == "ok" and isinstance(x.get("candidate"), dict)}
        novel = not any(x in pending | measured for x in actual) and len(actual) == len(set(actual))
        within_batch = len(obj.get("candidates", [])) <= current["payload"]["response_constraints"]["max_candidates"]
        def exact_provenance(candidate):
            proof = candidate.get("proposal_provenance", {})
            index = proof.get("proposal_index")
            return (isinstance(index, int) and not isinstance(index, bool) and 0 <= index < len(obj.get("candidates", []))
                and proof.get("request_sha256") == request_sha
                and proof.get("raw_proposal_sha256") == digest(obj["candidates"][index])
                and proof.get("normalized_recipe_sha256") == digest({k: candidate[k] for k in sorted(RECIPE_KEYS) if k in candidate}))
        provenance = all(exact_provenance(x) for x in accepted)
        passed = bool(accepted or actions) and not rejections and not additional and citations and novel and within_batch and provenance
        return {"production_contract_passed": passed, "accepted": accepted, "actions": actions,
            "rejections": rejections, "accepted_semantic_fingerprints": actual, "citations_bound": citations,
            "novelty_passed": novel, "max_batch_obeyed": within_batch, "production_provenance_bound": provenance,
            "additional_role_required_not_executed": additional, "empty_stop": not accepted and not actions and not rejections,
            "tool_actions_executed": 0, "fits": 0}
    finally:
        gen.close()

def prepare(args):
    repo, out = Path(args.repo).resolve(), Path(args.output).resolve()
    archive = repo / "submissions/frankenml_solution_v41_rev8_temporal_admission_candidate_flat.zip"
    if sha(archive) != ARCHIVE_SHA:
        raise ValueError("Candidate archive changed")
    out.mkdir(parents=True, exist_ok=False)
    source = out / "production_source"
    source.mkdir()
    with zipfile.ZipFile(archive) as z:
        if len(z.namelist()) != 57 or any(Path(n).name != n or not n.endswith(".py") for n in z.namelist()):
            raise ValueError("Expected exact flat Python package")
        z.extractall(source)
    load_source(out)
    case_records = []
    for config in CASES:
        case = capture_case(repo, config)
        planner, gen, messages = planner_generator(case)
        gen.close()
        p = out / (case["id"] + ".case.json")
        m = out / (case["id"] + ".messages.json")
        dump(p, case)
        dump(m, messages)
        case_records.append({"id": case["id"], "case": reference(p, out), "messages": reference(m, out),
            "messages_sha256": digest(messages), "history_records": len(case["history"]),
            "observed_fact_count": len(messages["payload"].get("observed_facts", [])),
            "measured_memory_entries": len(messages["payload"].get("measured_recipe_catalogue", {}).get("entries", []))})
    manifest = {"schema": "qwen38_reasoning_frozen_cases_v1", "status": "PREPARED_NOT_RUN", "created_utc": now(),
        "model": MODEL, "candidate_sha256": ARCHIVE_SHA, "helper_sha256": sha(__file__),
        "source_sha256": {p.name: sha(p) for p in sorted(source.glob("*.py"))}, "cases": case_records,
        "schedule": schedule([x["id"] for x in case_records]), "planned_paid_calls": 12,
        "absolute_timeout_seconds": 120, "maximum_sequential_call_seconds": 1440,
        "sdk_retries": 0, "repair_calls": 0, "coder_followup_calls": 0, "fits": 0, "paid_api_calls": 0,
        "external_data_read": False, "provider_endpoint": "REQUIRED_AT_RUN_AND_PINNED_IN_STARTED_RECEIPT",
        "transport": {"base_url": BASE_URL, "max_tokens": 8192, "response_format": {"type": "json_object"},
            "reasoning_enabled": True, "reasoning_exclude": True, "efforts": ["low", "medium"],
            "sampling": "No sampling overrides: exact production request; same fixed endpoint in both arms",
            "stream": False, "allow_fallbacks": False, "require_parameters": True},
        "qualification": "Production parse/envelope/citations/inherited semantics/novelty and request provenance. No quality, fit feasibility or tool execution claim. Additional coder requests are recorded without followup.",
        "pairing": "Exactly identical frozen system/user messages per case, alternate low-medium and medium-low. Cache telemetry retained; no independent-sample claim.",
        "selection": "No winner unless all six cases in an arm pass and reasoning/provider telemetry is present. Six pairs are a bounded interface/latency diagnostic, not a quality result."}
    dump(out / "manifest.json", manifest)
    print(canonical({"manifest": reference(out / "manifest.json"), "status": manifest["status"], "paid_api_calls": 0}))

def verify_bundle(path):
    path = Path(path).resolve()
    manifest = json.loads(path.read_text())
    bundle = path.parent
    if manifest["helper_sha256"] != sha(__file__) or manifest["candidate_sha256"] != ARCHIVE_SHA:
        raise ValueError("Helper/source binding mismatch")
    if manifest["model"] != MODEL or manifest["schedule"] != schedule([x["id"] for x in manifest["cases"]]) or len(manifest["schedule"]) != 12:
        raise ValueError("Frozen schedule mismatch")
    if {p.name: sha(p) for p in (bundle / "production_source").glob("*.py")} != manifest["source_sha256"]:
        raise ValueError("Exact production source mismatch")
    for case in manifest["cases"]:
        for key in ("case", "messages"):
            p = (bundle / case[key]["path"]).resolve()
            if not p.is_relative_to(bundle) or p.is_symlink() or sha(p) != case[key]["sha256"]:
                raise ValueError("Frozen case mismatch")
    return bundle, manifest

def summarize(rows):
    reported_providers = {r.get("response_provider") for r in rows}
    routing_consistent = (len(rows) == 12 and len(reported_providers) == 1 and None not in reported_providers
                          and all(r.get("model_route_verified") is True for r in rows))
    arms = {}
    for effort in ("low", "medium"):
        arm = [r for r in rows if r["effort"] == effort]
        arms[effort] = {"attempted_calls": len(arm), "contract_passed": sum(r.get("production_contract_passed", False) for r in arm),
            "comparison_eligible": routing_consistent and len(arm) == 6 and all(r.get("comparison_eligible", False) for r in arm),
            "median_wall_seconds_all_calls": statistics.median([r["wall_seconds"] for r in arm]) if arm else None,
            "median_transport_seconds_eligible": statistics.median([r["transport_wall_seconds"] for r in arm if r.get("comparison_eligible")]) if any(r.get("comparison_eligible") for r in arm) else None,
            "total_wall_seconds": sum(r["wall_seconds"] for r in arm),
            "reasoning_tokens_reported_sum": sum(r.get("reasoning_tokens") or 0 for r in arm),
            "reported_cost_sum": sum(r.get("cost") or 0 for r in arm),
            "reported_cost_complete": bool(arm) and all(r.get("cost") is not None for r in arm)}
    eligible = [k for k, v in arms.items() if v["comparison_eligible"]]
    return {"arms": arms, "fastest_all_case_eligible_arm": min(eligible, key=lambda k: arms[k]["total_wall_seconds"]) if eligible else None,
            "routing_consistent_across_all_twelve": routing_consistent,
            "winner_rule": "All six cells accepted with complete telemetry, identical reported provider across all twelve and exact model; minimize total wall including validation and failures, never transport median alone.",
            "quality_claim": False, "sample_pairs": 6, "automatic_policy_change": False}

async def run(args):
    if not args.execute_paid_calls:
        raise ValueError("run requires explicit --execute-paid-calls in the testing system")
    bundle, manifest = verify_bundle(args.manifest)
    # Validate provider before reading credentials or creating a call receipt.
    request_body({"system": "", "payload": {}}, "low", args.provider)
    key = os.environ.get(args.api_key_env, "").strip()
    if not key:
        raise ValueError("API key environment variable is unavailable; no call attempted")
    load_source(bundle)
    cases = {x["id"]: x for x in manifest["cases"]}
    prepared = {}
    for name, item in cases.items():
        case = json.loads((bundle / item["case"]["path"]).read_text())
        messages = json.loads((bundle / item["messages"]["path"]).read_text())
        planner, gen, rebuilt = planner_generator(case)
        gen.close()
        if rebuilt != messages or case["id"] != name:
            raise ValueError("Pre-call exact production context mismatch")
        prepared[name] = (case, messages)
    out = Path(args.output).resolve()
    config = {"manifest_sha256": sha(args.manifest), "helper_sha256": sha(__file__), "provider_endpoint": args.provider,
        "started_utc": now(), "planned_calls": 12, "automatic_retry": False, "credentials_saved": False,
        "api_key_source": "environment_in_testing_system", "fits": 0, "external_data_read": False}
    # One exclusive claim for this frozen 12-call experiment, even with a new
    # output directory. An interrupted call is not silently retried/resumed.
    config = redact_secret(config, key)
    dump(bundle / "run_once_claim.json", redact_secret({**config, "output": str(out)}, key))
    out.mkdir(parents=True, exist_ok=False)
    dump(out / "started.json", config)
    rows = []
    import httpx
    for entry in manifest["schedule"]:
        case, messages = prepared[entry["case"]]
        body = request_body(messages, entry["effort"], args.provider)
        request_sha = digest(body)
        stem = f"{entry['index']:02d}_{entry['case']}_{entry['effort']}"
        dump(out / (stem + ".started.json"), {**entry, "request_sha256": request_sha, "messages_sha256": digest(messages), "started_utc": now()})
        receipt = {**entry, "request_sha256": request_sha, "messages_sha256": digest(messages),
            "provider_endpoint_requested": args.provider, "absolute_timeout_seconds": 120,
            "request_attempts": 1, "production_contract_passed": False, "comparison_eligible": False,
            "fits": 0, "followup_calls": 0, "reasoning_content_saved": False}
        start = time.monotonic()
        try:
            async def request():
                async with httpx.AsyncClient(transport=httpx.AsyncHTTPTransport(retries=0), timeout=120, follow_redirects=False) as client:
                    response = await client.post(BASE_URL + "/chat/completions", json=body, headers={"Authorization": "Bearer " + key})
                    receipt["http_status"] = response.status_code
                    if response.status_code in {400, 401, 402, 403, 404, 422}:
                        receipt["fatal_request_configuration_or_authentication"] = True
                    response.raise_for_status()
                    return response.json()
            raw = await asyncio.wait_for(request(), timeout=120)
            selected = safe_response(raw)
            del raw
            safe = redact_secret(selected, key)
            safe["credential_echo_redacted"] = selected != safe
            del selected
            receipt.update(safe)
            receipt["transport_wall_seconds"] = time.monotonic() - start
            if safe["finish_reason"] != "stop":
                receipt["failure_stage"] = "non_stop_finish"
            else:
                receipt.update(validate_visible(case, messages, safe["visible_response"], request_sha))
                receipt["comparison_eligible"] = bool(receipt["production_contract_passed"]
                    and isinstance(safe["reasoning_tokens"], (int, float)) and safe["reasoning_tokens"] > 0
                    and safe["response_provider"] and safe["visible_token_derivation_valid"] and safe["model_route_verified"]
                    and not safe["credential_echo_redacted"])
                if not receipt["production_contract_passed"]:
                    receipt["failure_stage"] = "production_admission"
        except Exception as exc:
            receipt.update(error_type=type(exc).__name__, failure_stage=receipt.get("failure_stage", "transport_or_validation"))
            # Never serialize exception messages, response bodies, headers or SDK objects.
        receipt["wall_seconds"] = time.monotonic() - start
        receipt["completed_utc"] = now()
        receipt = redact_secret(receipt, key)
        dump(out / (stem + ".receipt.json"), receipt)
        rows.append(receipt)
        print(canonical({k: receipt.get(k) for k in ("index", "case", "effort", "production_contract_passed", "wall_seconds", "failure_stage")}), flush=True)
        if receipt.get("fatal_request_configuration_or_authentication"):
            break
    dump(out / "summary.json", {"schema": "qwen38_reasoning_comparison_v1", "status": "COMPLETED" if len(rows) == 12 else "STOPPED_FATAL_NO_RESUME", **config,
        "actual_calls": len(rows), "records": [reference(p, out) for p in sorted(out.glob("*.receipt.json"))],
        **summarize(rows), "retries": 0, "fits": 0, "external_data_read": False})

def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--repo", required=True)
    prep.add_argument("--output", required=True)
    live = sub.add_parser("run")
    live.add_argument("--manifest", required=True)
    live.add_argument("--provider", required=True, help="One exact OpenRouter endpoint slug capable of all frozen parameters")
    live.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    live.add_argument("--output", required=True)
    live.add_argument("--execute-paid-calls", action="store_true")
    args = p.parse_args()
    try:
        prepare(args) if args.command == "prepare" else asyncio.run(run(args))
    except Exception as exc:
        print(canonical({"status": "ERROR_NO_AUTOMATIC_RETRY", "error_type": type(exc).__name__}), file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
