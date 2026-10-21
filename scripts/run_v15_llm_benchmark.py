#!/usr/bin/env python3
"""Freeze, run and evaluate previous-offline/current-offline/current-LLM modes.

`freeze` seals source, task inputs, evaluator files and common settings.
`run` never opens evaluator labels. `evaluate` refuses to score until all three
agent modes and every independent reference have finished every sealed case.
Credentials come only from environment;
missing/failed LLM activity cannot silently pass as an LLM experiment.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_external_benchmark import digest, read_json, score_values

MODES = ("previous_offline", "offline", "adaptive")
INPUTS = ("task.md", "data/train.csv", "data/test.csv", "data/data_dictionary.csv", "data/sample_submission.csv")


def sha_text(value):
    return hashlib.sha256(value.encode()).hexdigest()


def redactor(secrets=()):
    values = sorted((s for s in secrets if s), key=len, reverse=True)
    def clean(value):
        if not isinstance(value, str):
            value = json.dumps(value, ensure_ascii=False, default=str, allow_nan=False)
        for secret in values:
            value = value.replace(secret, "[REDACTED]")
        value = re.sub(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]+", r"\1[REDACTED]", value)
        return re.sub(r"\bsk-[A-Za-z0-9_-]{8,}\b", "[REDACTED]", value)
    return clean


def write_json(path, value, clean=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False, default=str)
    path.write_text((clean(text) if clean else text) + "\n")


def jsonl(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def provider_identity(require_key=False):
    model = os.environ.get("OPENAI_MODEL", "").strip()
    base = os.environ.get("OPENAI_BASE_URL", "").strip().rstrip("/")
    parsed = urllib.parse.urlsplit(base)
    missing = [name for name, value in (("OPENAI_MODEL", model), ("OPENAI_BASE_URL", base)) if not value]
    if require_key and not os.environ.get("OPENAI_API_KEY", "").strip():
        missing.append("OPENAI_API_KEY")
    if missing:
        raise ValueError("Required environment variables are absent: " + ", ".join(missing))
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password or parsed.query:
        raise ValueError("OPENAI_BASE_URL must be an HTTP(S) endpoint without credentials or query parameters")
    headers = os.environ.get("FRANKEN_LLM_PROVIDER_HEADERS", "none")
    if headers not in {"none", "opencode_go"}:
        raise ValueError("Unsupported FRANKEN_LLM_PROVIDER_HEADERS")
    return {"model": model, "base_url_sha256": sha_text(base), "api_format": "chat_completions",
            "provider_headers": headers}


def audit_llm(report, trials, llm_events, mode, eligible=True):
    """Derive activity from model-worker evidence and actual API event records.

    Selection weight and quality improvements are outcomes, never success gates.
    A generated-feature fit is required across the eligible suite, not per task.
    """
    usage = report.get("llm_usage", {})
    indexed = {r["trial_id"]: r for r in trials}
    positions = {r["trial_id"]: i for i, r in enumerate(trials)}
    builtins = {r.get("semantic_fingerprint") for r in trials
                if r.get("origin") != "llm" and r.get("semantic_fingerprint")}
    llm = [r for r in trials if r.get("origin") == "llm"]
    trained = [r for r in llm if r.get("status") == "ok" and r.get("worker_started") and r.get("training_completed")]
    novel = [r for r in trained if r.get("semantic_fingerprint")
             and r["semantic_fingerprint"] not in builtins]
    features = [r for r in trained if r.get("feature_applied") and r.get("feature_code_sha256")
                and r.get("candidate", {}).get("feature_code")]
    changed_features = [r for r in features if r.get("feature_delta", {}).get("changed") is True]
    responses = [e for e in llm_events if e.get("event") == "response" and e.get("status") == "ok"]
    requests = [e for e in llm_events if e.get("event") == "request"]
    request_hashes = {(e.get("call"), e.get("request_sha256")) for e in requests if e.get("request_sha256")}
    real_responses = [e for e in responses if (e.get("call"), e.get("request_sha256")) in request_hashes
                      and e.get("response_model") and e.get("response")]
    claim_replay = [_replay_claims(r, requests, real_responses) for r in trained]
    replayed_ids = {row["trial_id"] for row in claim_replay if row["passed"]}
    verified_claims = [r for r in trained if _verified_claims(r) and r["trial_id"] in replayed_ids]
    evidence_verified, evidence_mismatches, failed_feedback = [], [], []
    repair_feedback = []
    diagnostic_feedback = []
    for request in requests:
        summary = request.get("evidence_summary", {})
        if summary.get("has_execution_error") or summary.get("error_sha256"):
            repair_feedback.append({"call": request.get("call"), "purpose": request.get("purpose"),
                                    "error_sha256": summary.get("error_sha256")})
            for record in trials:
                error = str(record.get("error", ""))
                if error and summary.get("error_sha256") in {sha_text(error), sha_text(error[-2500:])}:
                    failed_feedback.append(record["trial_id"])
        for evidence in summary.get("trial_evidence", []):
            trial_id = evidence.get("trial_id")
            record = indexed.get(trial_id)
            if record is None:
                evidence_mismatches.append({"call": request.get("call"), "trial_id": trial_id, "reason": "unknown_trial"})
                continue
            comparable = [key for key in ("status", "score", "utility") if key in evidence]
            if not comparable or any(evidence[key] != record.get(key) for key in comparable):
                evidence_mismatches.append({"call": request.get("call"), "trial_id": trial_id, "reason": "outcome_mismatch"})
                continue
            evidence_verified.append({"call": request.get("call"), "purpose": request.get("purpose"), "trial_id": trial_id})
            if evidence.get("diagnostic_keys"):
                diagnostic_feedback.append(trial_id)
            if record.get("status") != "ok" and evidence.get("error_sha256"):
                original_error = str(record.get("error", ""))
                if evidence["error_sha256"] in {sha_text(original_error), sha_text(original_error[-1200:]), sha_text(original_error[-2500:])}:
                    failed_feedback.append(trial_id)
                else:
                    evidence_mismatches.append({"call": request.get("call"), "trial_id": trial_id, "reason": "error_mismatch"})
    lineage = []
    for record in llm:
        candidate = record.get("candidate", {})
        parent_id = candidate.get("parent_id")
        parent = indexed.get(parent_id)
        valid_parent = parent is not None and positions[parent_id] < positions[record["trial_id"]]
        utility_delta = (float(record["utility"]) - float(parent["utility"])) if (
            valid_parent and record.get("utility") is not None and parent.get("utility") is not None) else None
        lineage.append({"trial_id": record["trial_id"], "parent_id": parent_id,
                        "parent_precedes_child": valid_parent, "changed_component": candidate.get("changed_component"),
                        "feature_code_sha256": record.get("feature_code_sha256"),
                        "feature_delta": record.get("feature_delta"),
                        "semantic_fingerprint": record.get("semantic_fingerprint"),
                        "effective_parent_diff": record.get("effective_parent_diff"),
                        "failure": record.get("failure"), "evidence_audit": record.get("evidence_audit"),
                        "evidence_claims": candidate.get("evidence_claims", []),
                        "status": record.get("status"), "utility_delta_from_parent": utility_delta,
                        "hypothesis": candidate.get("hypothesis"), "reference_ids": candidate.get("reference_ids", [])})
    selected = report.get("selection", {}).get("members", []) if report.get("selection") else []
    selected_llm = [m for m in selected if indexed.get(m.get("trial_id"), {}).get("origin") == "llm"]
    # Failure feedback is required only if a later research call demonstrably
    # saw a newer trial. No failures are manufactured to satisfy this check.
    feedback_positions = [positions[row["trial_id"]] for row in evidence_verified]
    latest_feedback = max(feedback_positions, default=-1)
    failures_eligible = [r["trial_id"] for r in trials[:latest_feedback + 1] if r.get("status") != "ok"]
    failure_feedback_ok = not failures_eligible or bool(set(failures_eligible) & set(failed_feedback))
    gates = {"responses_have_request_and_model_evidence": bool(real_responses),
             "usage_confirms_real_schema_valid_responses": usage.get("http_successful_calls", 0) > 0 and usage.get("successful_calls", 0) > 0,
             "novel_llm_candidate_trained": bool(novel), "measured_trial_feedback_observed": bool(evidence_verified),
             "verified_observed_fact_citations_trained": bool(verified_claims),
             "trained_fact_citations_match_exact_request": bool(trained) and all(row["passed"] for row in claim_replay),
             "feedback_outcomes_match_trials": not evidence_mismatches,
             "prior_execution_failure_feedback_when_applicable": failure_feedback_ok}
    if mode != "adaptive":
        gates = {"no_llm_api_calls": usage.get("calls_attempted", usage.get("calls", 0)) == 0 and not requests,
                 "no_llm_trials": not llm, "no_generated_features": not features}
    return {"eligible": eligible, "gates": gates, "passed": all(gates.values()),
            "real_responses": len(real_responses), "llm_trials": len(llm), "trained_llm_trials": len(trained),
            "novel_relative_to_observed_builtin_trials": len(novel), "generated_feature_trained_trials": len(features),
            "verified_evidence_claims_trained_trials": len(verified_claims),
            "verified_evidence_claims_trial_ids": [r["trial_id"] for r in verified_claims],
            "trained_claim_replay": claim_replay,
            "generated_feature_trial_ids": [r["trial_id"] for r in features],
            "changed_generated_feature_trained_trials": len(changed_features),
            "changed_generated_feature_trial_ids": [r["trial_id"] for r in changed_features],
            "feedback_evidence": evidence_verified, "feedback_mismatches": evidence_mismatches,
            "diagnostic_feedback_trial_ids": sorted(set(diagnostic_feedback)),
            "prior_failed_trials_eligible_for_feedback": failures_eligible,
            "execution_failure_feedback_trial_ids": sorted(set(failed_feedback)),
            "repair_error_feedback": repair_feedback,
            "lineage": lineage, "selected_llm_weight": sum(float(m["weight"]) for m in selected_llm),
            "trained_llm_trials_with_prior_measured_parent": sum(
                item["parent_precedes_child"] and item["status"] == "ok"
                and any(e["trial_id"] == item["parent_id"] for e in evidence_verified) for item in lineage),
            "selected_llm_trial_ids": [m["trial_id"] for m in selected_llm], "usage": usage,
            "novelty_limit": "Saved executor-semantic fingerprints compared with observed built-in trials; missing semantic fingerprints never prove novelty. Free-form reasoning remains unverified.",
            "quality_claim": "Parent differences and selected weights are internal outcomes; paired outer evaluation estimates complete-mode quality"}


def _verified_claims(record):
    """Require real checked claims, rather than a flag on an empty audit."""
    audit = record.get("evidence_audit", {})
    checks = audit.get("checks", [])
    claims = record.get("candidate", {}).get("evidence_claims", [])
    return (audit.get("passed") is True and audit.get("status") == "passed" and not audit.get("errors")
            and isinstance(checks, list) and bool(checks) and isinstance(claims, list)
            and len(checks) == len(claims) == audit.get("claims_checked")
            and all(isinstance(check, dict) and check.get("passed") is True
                    and isinstance(claims[index], dict)
                    and check.get("fact_id") == claims[index].get("fact_id")
                    for index, check in enumerate(checks)))


def _same_observed_value(expected, actual):
    """Replay the scalar citation contract independently of the agent code."""
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(expected) is type(actual) and expected == actual
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isfinite(expected) and math.isfinite(actual) and math.isclose(expected, actual, rel_tol=0., abs_tol=1e-6)
    return isinstance(expected, str) and isinstance(actual, str) and expected == actual


def _replay_claims(record, requests, responses):
    """Bind each trained candidate to its actual successful request catalogue.

    A positive saved audit is insufficient. Only the catalogue captured after
    context trimming for the exact call/request pair can ground a citation.
    This verifies structured observations, never free-form causal reasoning.
    """
    result = {"trial_id": record.get("trial_id"), "passed": False, "claims_checked": 0}
    audit = record.get("evidence_audit", {})
    identity = (audit.get("call"), audit.get("request_sha256"))
    matching = [event for event in requests if (event.get("call"), event.get("request_sha256")) == identity]
    if (not identity[0] or not identity[1] or len(matching) != 1
            or not any((event.get("call"), event.get("request_sha256")) == identity for event in responses)):
        return {**result, "reason": "missing_exact_successful_request"}
    summary = matching[0].get("evidence_summary", {})
    facts = summary.get("observed_facts")
    if not isinstance(facts, list):
        return {**result, "reason": "missing_actual_request_catalog"}
    known = {}
    for fact in facts:
        if (not isinstance(fact, dict) or not isinstance(fact.get("fact_id"), str) or not fact["fact_id"]
                or fact["fact_id"] in known or not isinstance(fact.get("value"), (bool, int, float, str))
                or isinstance(fact["value"], float) and not math.isfinite(fact["value"])):
            return {**result, "reason": "invalid_actual_request_catalog"}
        known[fact["fact_id"]] = fact["value"]
    actual_sha = sha_text(json.dumps(facts, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False))
    if summary.get("observed_facts_sha256") != actual_sha or audit.get("observed_facts_sha256") != actual_sha:
        return {**result, "reason": "actual_request_catalog_hash_mismatch"}
    claims = record.get("candidate", {}).get("evidence_claims", [])
    if not isinstance(claims, list) or known and not claims:
        return {**result, "reason": "missing_or_invalid_claims"}
    seen = set()
    for index, claim in enumerate(claims):
        fact_id = claim.get("fact_id") if isinstance(claim, dict) else None
        if (not isinstance(fact_id, str) or fact_id not in known or fact_id in seen
                or not _same_observed_value(known[fact_id], claim.get("value"))):
            return {**result, "reason": "claim_does_not_match_actual_request", "claim_index": index,
                    "fact_id": fact_id}
        seen.add(fact_id)
    return {**result, "passed": True, "claims_checked": len(claims), "call": identity[0],
            "request_sha256": identity[1], "observed_facts_sha256": actual_sha}


def mode_archive(protocol, mode):
    if mode not in MODES:
        raise ValueError("Unknown benchmark mode")
    prefix = "previous_" if mode == "previous_offline" else ""
    return Path(protocol[prefix + "archive"]), protocol[prefix + "archive_sha256"]


def reference_contract(path, cases, archive_sha256):
    """Hash-check reference dependencies and data without opening label arrays."""
    path = Path(path)
    reference = read_json(path)
    if not reference or reference.get("archive_sha256") != archive_sha256:
        raise ValueError("Reference protocol must freeze the current release")
    if set(reference.get("cases", {})) != set(cases):
        raise ValueError("Reference protocol must include exactly every agent case")
    for name, case in cases.items():
        other = reference["cases"][name]
        for key in ("input_sha256", "evaluator_sha256", "metadata"):
            if other.get(key) != case.get(key):
                raise ValueError("Reference case differs from the frozen agent inputs: " + name)
    for source, expected in reference.get("dependencies", {}).items():
        if digest(source) != expected:
            raise ValueError("Reference dependency changed after freeze: " + str(source))
    if not reference.get("dependencies"):
        raise ValueError("Reference protocol does not freeze its implementation")
    return reference


def freeze(args):
    destination = args.output_root.resolve() / "protocol.json"
    if destination.exists():
        raise FileExistsError("A sealed protocol cannot be overwritten")
    if not (10 <= args.seconds <= 10620 and 1 <= args.trials <= 200 and 1 <= args.threads <= 8
            and 512 <= args.memory_mb <= 28000 and 0 <= args.seed <= 2147483647
            and 1 <= args.llm_max_calls <= 1000 and 128 <= args.llm_max_tokens <= 1000000
            and 8000 <= args.llm_context_chars <= 100000):
        raise ValueError("Settings must fall within the agent's supported limits; silent clamping is forbidden")
    archive, previous = args.archive.resolve(), args.previous_archive.resolve()
    for release in (archive, previous):
        with zipfile.ZipFile(release) as z:
            names = z.namelist()
            if len(names) != len(set(names)) or any(Path(n).name != n or "\\" in n for n in names):
                raise ValueError("Archive must contain unique flat files")
    cases = {}
    for directory in args.case:
        directory = directory.resolve()
        name = directory.name
        if name in cases:
            raise ValueError("Duplicate case name")
        metadata = read_json(directory / "metadata.json")
        if not metadata:
            raise ValueError("Case metadata is missing")
        labels = directory.parent.parent / "evaluator" / f"{name}.npz"
        cases[name] = {"path": str(directory), "metadata": metadata,
                       "input_sha256": {p: digest(directory / p) for p in (*INPUTS, "metadata.json")},
                       "evaluator_path": str(labels), "evaluator_sha256": digest(labels),
                       "llm_eligible": True}
    reference_path = args.reference_protocol.resolve()
    reference_contract(reference_path, cases, digest(archive))
    settings = {"seconds": args.seconds, "trials": args.trials, "threads": args.threads,
                "memory_mb": args.memory_mb, "seed": args.seed, "llm_loop": "adaptive", "llm_features": True,
                "llm_max_calls": args.llm_max_calls, "llm_max_tokens": args.llm_max_tokens,
                "llm_context_chars": args.llm_context_chars, "policy": "portfolio"}
    references = sorted(set((ROOT / "scripts").glob("run_*reference.py"))
                        | set((ROOT / "scripts").glob("run_*references.py")))
    protocol = {"schema_version": 2, "created_utc": datetime.now(timezone.utc).isoformat(),
                "archive": str(archive), "archive_sha256": digest(archive), "settings": settings,
                "previous_archive": str(previous), "previous_archive_sha256": digest(previous),
                "reference_protocol": str(reference_path), "reference_protocol_sha256": digest(reference_path),
                "provider": provider_identity(), "modes": list(MODES), "cases": cases,
                "runner_sha256": digest(__file__), "scorer_sha256": digest(ROOT / "scripts/run_external_benchmark.py"),
                "reference_script_sha256": {p.name: digest(p) for p in references},
                "outer_label_policy": "No evaluator labels opened by run; evaluate only after every mode and every reference finishes all cases",
                "comparison": "Current offline/adaptive use the same immutable release, outer rows and inner seed; previous_offline uses a separately frozen prior release. All modes share CPU/wall/trial limits and LLM/API time counts toward wall budget.",
                "inner_split_policy": "Only current offline/adaptive must have identical inner splits. Prior ranking release has no reserved confirmation partition and may differ.",
                "selection_rule": "No run mode, source, seed, feature or reference recipe is selected using outer scores",
                "required_suite_evidence": "Every adaptive case including anomalies requires real responses, a semantically novel trained LLM proposal, measured feedback and at least one trained proposal with verified observed-fact citations. At least one changed generated-feature model must train across the suite.",
                "research_contract": "verified_evidence_v1",
                "anomaly_limitation": "Anomaly LLM proposals use label-free diagnostics and bounded exploratory blending. Internal AUC/AP and causal quality gains are not observable.",
                "token_policy": "Aggregate observed output budget gates later API calls; provider controls each response limit; missing usage remains unknown",
                "test_labels_supplied_to_agent": False, "credentials_saved": False}
    write_json(destination, protocol)
    print(json.dumps({"protocol": str(destination), "sha256": digest(destination), "cases": list(cases)}))


def verify_protocol(path):
    protocol = read_json(path)
    if not protocol or digest(protocol["archive"]) != protocol["archive_sha256"]:
        raise ValueError("Release changed after freeze")
    if digest(protocol["previous_archive"]) != protocol["previous_archive_sha256"]:
        raise ValueError("Previous release changed after freeze")
    if protocol.get("modes") != list(MODES) or any(not case.get("llm_eligible") for case in protocol["cases"].values()):
        raise ValueError("V15 requires all three modes and every route is LLM eligible")
    if digest(protocol["reference_protocol"]) != protocol["reference_protocol_sha256"]:
        raise ValueError("Reference protocol changed after freeze")
    reference_contract(protocol["reference_protocol"], protocol["cases"], protocol["archive_sha256"])
    if digest(__file__) != protocol["runner_sha256"] or digest(ROOT / "scripts/run_external_benchmark.py") != protocol["scorer_sha256"]:
        raise ValueError("Benchmark implementation changed after freeze")
    for name, expected in protocol.get("reference_script_sha256", {}).items():
        if digest(ROOT / "scripts" / name) != expected:
            raise ValueError("Reference implementation changed after freeze: " + name)
    for name, case in protocol["cases"].items():
        if any(digest(Path(case["path"]) / p) != h for p, h in case["input_sha256"].items()):
            raise ValueError("Case inputs changed after freeze: " + name)
        if digest(case["evaluator_path"]) != case["evaluator_sha256"]:
            raise ValueError("Evaluator changed after freeze: " + name)
    return protocol


def run(args):
    protocol = verify_protocol(args.protocol)
    case = protocol["cases"][args.case]
    adaptive = args.mode == "adaptive"
    if adaptive and case["llm_eligible"] and provider_identity(require_key=True) != protocol["provider"]:
        raise ValueError("Provider identity changed after freeze")
    settings = protocol["settings"]
    cpus = subprocess.check_output(["taskset", "-c", args.cpus, sys.executable, "-c", "import os; print(len(os.sched_getaffinity(0)))"], text=True)
    if int(cpus) != settings["threads"]:
        raise ValueError("CPU affinity cardinality must equal sealed thread count")
    root = args.protocol.resolve().parent / "runs" / args.mode / args.case
    task = root / "task"
    task.mkdir(parents=True, exist_ok=False)
    source = Path(case["path"])
    for name in INPUTS:
        dest = task / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, dest)
    archive, archive_sha256 = mode_archive(protocol, args.mode)
    with zipfile.ZipFile(archive) as z:
        release = {n: z.read(n) for n in z.namelist()}
    for name, data in release.items():
        (task / name).write_bytes(data)
    clean = redactor([os.environ.get("OPENAI_API_KEY", "")])
    env = {k: v for k, v in os.environ.items() if not k.startswith("FRANKEN_")}
    if not adaptive or not case["llm_eligible"]:
        env.pop("OPENAI_API_KEY", None)
    env.update(FRANKEN_LLM="1" if adaptive and case["llm_eligible"] else "0",
               FRANKEN_SECONDS=str(settings["seconds"]), FRANKEN_MAX_TRIALS=str(settings["trials"]),
               FRANKEN_THREADS=str(settings["threads"]), FRANKEN_MEMORY_MB=str(settings["memory_mb"]),
               FRANKEN_SEED=str(settings["seed"]), FRANKEN_LLM_LOOP="adaptive", FRANKEN_LLM_FEATURES="1",
               FRANKEN_LLM_API_FORMAT="chat_completions", FRANKEN_LLM_THINKING="default",
               FRANKEN_LLM_PROVIDER_HEADERS=protocol["provider"].get("provider_headers", "none"),
               FRANKEN_LLM_MAX_CALLS=str(settings["llm_max_calls"]), FRANKEN_LLM_MAX_TOKENS=str(settings["llm_max_tokens"]),
               FRANKEN_LLM_CONTEXT_CHARS=str(settings["llm_context_chars"]), FRANKEN_POLICY="portfolio",
               OMP_NUM_THREADS=str(settings["threads"]), OPENBLAS_NUM_THREADS=str(settings["threads"]),
               MKL_NUM_THREADS=str(settings["threads"]))
    started = time.monotonic()
    write_json(root / "launch.json", {"protocol_sha256": digest(args.protocol), "mode": args.mode, "case": args.case,
                                      "archive_sha256": archive_sha256, "cpus": args.cpus, "settings": settings,
                                      "started_utc": datetime.now(timezone.utc).isoformat()})
    process = subprocess.Popen(["taskset", "-c", args.cpus, sys.executable, "solution.py", "task.md"], cwd=task,
                               env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               encoding="utf-8", errors="replace", start_new_session=True)
    def drain():
        with (root / "launch.log").open("w") as log:
            for line in process.stdout:
                log.write(clean(line))
                log.flush()
    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    try:
        code = process.wait(timeout=settings["seconds"] + 45)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        code = 124
    reader.join(timeout=10)
    runtime, report = read_json(task / "frankenml_runtime.json"), read_json(task / "frankenml_report.json")
    work = Path(report.get("run_directory", str(task / "no_report")))
    # Never trust a report-selected path outside this run's task directory.
    if not work.resolve().is_relative_to(task.resolve()):
        raise ValueError("Report run directory is outside the isolated task")
    trials = read_json(work / "trials.json") or []
    llm_events = jsonl(work / "llm_events.jsonl")
    audit = audit_llm(report, trials, llm_events, args.mode, case["llm_eligible"])
    checks = {"exit_zero": code == 0, "wall_budget": time.monotonic() - started <= settings["seconds"] + 45,
              "source_hashes_match_archive": all((task / n).read_bytes() == b for n, b in release.items()),
              "inputs_match_protocol": all(digest(task / n) == case["input_sha256"][n] for n in INPUTS),
              "submission_verified": runtime.get("submission_verified") is True,
              "full_refit_complete": runtime.get("submission_provenance", {}).get("full_refit_complete") is True,
              "task_type_matches": report.get("task_type") == case["metadata"]["task_type"],
              "metric_matches": report.get("metric") == case["metadata"]["metric"],
              "llm_mode_evidence": audit["passed"]}
    text_redactions = 0
    for path in task.rglob("*"):
        if path.is_file() and "data" not in path.relative_to(task).parts and path.suffix in {".json", ".jsonl", ".log", ".txt"}:
            text = path.read_text(errors="replace")
            sanitized = clean(text)
            if sanitized != text:
                path.write_text(sanitized)
                text_redactions += 1
    result = {"mode": args.mode, "case": args.case, "completed": True, "returncode": code,
              "protocol_sha256": digest(args.protocol), "archive_sha256": archive_sha256,
              "wall_seconds": round(time.monotonic() - started, 3), "checks": checks,
              "passed_pre_outer": all(checks.values()), "llm_audit": audit, "runtime": runtime, "report": report,
              "submission_sha256": digest(task / "submission.csv") if (task / "submission.csv").exists() else None,
              "text_artifacts_additionally_redacted": text_redactions, "outer_labels_opened": False,
              "failure_diagnostics": {
                  "failed_checks": [name for name, passed in checks.items() if not passed],
                  "failed_llm_gates": [name for name, passed in audit["gates"].items() if not passed],
                  "failed_trials": [{"trial_id": r.get("trial_id"), "origin": r.get("origin"),
                                     "family": r.get("candidate", {}).get("family"), "status": r.get("status"),
                                     "feature_applied": r.get("feature_applied", False),
                                     "training_completed": r.get("training_completed", False),
                                     "semantic_fingerprint": r.get("semantic_fingerprint"),
                                     "effective_parent_diff": r.get("effective_parent_diff"),
                                     "failure": r.get("failure"), "evidence_audit": r.get("evidence_audit"),
                                     "error": str(r.get("error", ""))[-2000:]}
                                    for r in trials if r.get("status") != "ok"],
                  "api_errors": [{"call": e.get("call"), "purpose": e.get("purpose"),
                                  "http_status": e.get("http_status"), "exception_type": e.get("exception_type"),
                                  "error": e.get("error"), "elapsed_seconds": e.get("elapsed_seconds")}
                                 for e in llm_events if e.get("event") == "response" and e.get("status") != "ok"]}}
    write_json(root / "result.json", result, clean)
    write_json(root / "llm_audit.json", audit, clean)
    print(json.dumps({k: result[k] for k in ("case", "mode", "returncode", "passed_pre_outer", "wall_seconds")}))
    return 0 if result["passed_pre_outer"] else 1


def completed_agent_runs(protocol_path, protocol):
    """Preflight every completed run and frozen prediction before any labels.

    An explicitly failed run may have no prediction. A successful run cannot;
    any existing prediction must match its completion receipt, even after a
    failed run. Callers use this same barrier for both agent/reference scoring.
    """
    root = Path(protocol_path).resolve().parent
    results = {}
    for name in protocol["cases"]:
        for mode in MODES:
            result = read_json(root / "runs" / mode / name / "result.json")
            if (not result.get("completed") or result.get("protocol_sha256") != digest(protocol_path)
                    or result.get("mode") != mode or result.get("case") != name
                    or result.get("archive_sha256") != mode_archive(protocol, mode)[1]):
                raise ValueError("All modes and cases must finish under the same protocol before outer evaluation: " + mode + "/" + name)
            prediction = root / "runs" / mode / name / "task/submission.csv"
            expected = result.get("submission_sha256")
            if expected:
                if not prediction.is_file() or digest(prediction) != expected:
                    raise ValueError("Agent prediction missing or changed after run completion: " + mode + "/" + name)
            elif prediction.exists() or result.get("passed_pre_outer"):
                raise ValueError("Agent prediction has no frozen completion hash: " + mode + "/" + name)
            results[(name, mode)] = result
    return results


def evaluate(args):
    import numpy as np
    import pandas as pd
    protocol = verify_protocol(args.protocol)
    root = args.protocol.resolve().parent
    destination = root / "comparison.json"
    if destination.exists():
        raise FileExistsError("Outer evaluation is immutable; inspect the existing comparison")
    results = completed_agent_runs(args.protocol, protocol)
    # This barrier precedes every label-array load, including labels of a case
    # whose own agent/reference runs have already completed successfully.
    reference_path = Path(protocol["reference_protocol"])
    reference_runs = {}
    for name in protocol["cases"]:
        result = read_json(reference_path.parent / name / "run_result.json")
        if (result.get("completed") is not True or result.get("case") != name
                or result.get("protocol_sha256") != protocol["reference_protocol_sha256"]):
            raise ValueError("Every independent reference must finish before outer evaluation: " + name)
        if result.get("passed_pre_outer"):
            receipt = result.get("prediction_freeze", {})
            predictions = reference_path.parent / name / "predictions.npz"
            if (receipt.get("completed") is not True
                    or receipt.get("protocol_sha256") != protocol["reference_protocol_sha256"]
                    or digest(predictions) != receipt.get("prediction_sha256")):
                raise ValueError("Reference predictions or receipt changed after completion: " + name)
        reference_runs[name] = result
    rows = []
    for name, case in protocol["cases"].items():
        meta = case["metadata"]
        source = Path(case["path"])
        ids = meta["id_columns"]
        train = pd.read_csv(source / "data/train.csv", dtype={c: str for c in ids})
        test = pd.read_csv(source / "data/test.csv", dtype={c: str for c in ids})
        sample = pd.read_csv(source / "data/sample_submission.csv", dtype={c: str for c in ids})
        with np.load(case["evaluator_path"], allow_pickle=False) as labels:
            truth, expected_ids = labels["y_true"], labels["row_ids"].astype(str)
        entry = {"case": name, "task_type": meta["task_type"], "metric": meta["metric"], "modes": {}}
        for mode in MODES:
            result = results[(name, mode)]
            path = root / "runs" / mode / name / "task/submission.csv"
            scores, error, schema_valid = {}, None, False
            try:
                if not result["submission_sha256"] or digest(path) != result["submission_sha256"]:
                    raise ValueError("Prediction missing or changed after run exit")
                pred = pd.read_csv(path, dtype={c: str for c in ids})
                schema_valid = (pred.columns.tolist() == sample.columns.tolist() and len(pred) == len(test)
                                and pred[ids].equals(test[ids]) and np.array_equal(test[ids[0]].astype(str), expected_ids)
                                and (not meta.get("target") or meta["target"] not in test))
                if not schema_valid:
                    raise ValueError("Prediction or label-separation contract failed")
                outputs = [str(c) for c in meta["class_labels"]] if meta["metric"] == "log_loss" else [c for c in sample if c not in ids]
                scores = score_values(meta, truth, pred[outputs].to_numpy(), train, test)
            except Exception as exc:
                error = type(exc).__name__ + ": " + str(exc)
            entry["modes"][mode] = {"passed": result["passed_pre_outer"] and schema_valid and not error,
                                    "outer_metrics": scores, "error": error, "wall_seconds": result["wall_seconds"],
                                    "llm_audit": result["llm_audit"], "split_hash": result["report"].get("split_hash"),
                                    "failure_diagnostics": result.get("failure_diagnostics", {})}
        off, on = entry["modes"]["offline"], entry["modes"]["adaptive"]
        entry["same_inner_split"] = off["split_hash"] is not None and off["split_hash"] == on["split_hash"]
        entry["same_inner_split_scope"] = "current_offline_vs_current_adaptive_only"
        entry["previous_inner_split_comparison_required"] = False
        if meta["metric"] in off["outer_metrics"] and meta["metric"] in on["outer_metrics"]:
            delta = on["outer_metrics"][meta["metric"]] - off["outer_metrics"][meta["metric"]]
            entry["adaptive_minus_offline"] = delta
            entry["improvement_positive"] = -delta if meta["metric"] in {"rmse", "rmsle", "log_loss"} else delta
        previous = entry["modes"]["previous_offline"]
        for mode in ("offline", "adaptive"):
            current = entry["modes"][mode]
            if meta["metric"] in previous["outer_metrics"] and meta["metric"] in current["outer_metrics"]:
                delta = current["outer_metrics"][meta["metric"]] - previous["outer_metrics"][meta["metric"]]
                entry[mode + "_minus_previous_offline"] = delta
                entry[mode + "_improvement_vs_previous_positive"] = (
                    -delta if meta["metric"] in {"rmse", "rmsle", "log_loss"} else delta)
        rows.append(entry)
    eligible = [row for row in rows if protocol["cases"][row["case"]]["llm_eligible"]]
    suite = {"all_modes_valid": all(m["passed"] for r in rows for m in r["modes"].values()),
             "all_reference_runs_completed_before_outer": True,
             "all_reference_runs_passed_pre_outer": all(r.get("passed_pre_outer") is True for r in reference_runs.values()),
             "same_inner_split_all_cases": all(row["same_inner_split"] for row in rows),
             "changed_generated_feature_trained_in_eligible_suite": any(r["modes"]["adaptive"]["llm_audit"]["changed_generated_feature_trained_trials"] > 0 for r in eligible)}
    comparison = {"protocol_sha256": digest(args.protocol), "archive_sha256": protocol["archive_sha256"],
                  "previous_archive_sha256": protocol["previous_archive_sha256"],
                  "reference_protocol_sha256": protocol["reference_protocol_sha256"],
                  "reference_fit_gate": {name: {"completed": r["completed"], "passed_pre_outer": r["passed_pre_outer"]}
                                         for name, r in reference_runs.items()},
                  "evaluated_utc": datetime.now(timezone.utc).isoformat(), "suite_gates": suite,
                  "passed": all(suite.values()), "cases": rows,
                  "limitations": ["One sealed split per case; no statistical-significance claim",
                                  "Native LLM provider can be nondeterministic; failed API calls consume run budget",
                                  "Selected LLM weights and parent differences do not establish causal feature effects",
                                  "Observed-fact citation checks verify structured observations, not free-form analysis or Grandmaster capability",
                                  "Previous ranking release uses a different inner validation design; only current offline/adaptive are paired on the same inner split",
                                  "Anomaly diagnostics do not expose labels or estimate internal AUC/AP",
                                  "No comparison of standalone public leaderboard scores across incompatible splits"]}
    write_json(destination, comparison)
    print(json.dumps({"comparison": str(destination), "passed": comparison["passed"], "suite_gates": suite}))
    return 0 if comparison["passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("freeze")
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--previous-archive", type=Path, required=True)
    p.add_argument("--reference-protocol", type=Path, required=True)
    p.add_argument("--case", type=Path, action="append", required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--seconds", type=int, default=900)
    p.add_argument("--trials", type=int, default=24)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--memory-mb", type=int, default=8192)
    p.add_argument("--seed", type=int, default=20261024)
    p.add_argument("--llm-max-calls", type=int, default=8)
    p.add_argument("--llm-max-tokens", type=int, default=24000)
    p.add_argument("--llm-context-chars", type=int, default=18000)
    p = commands.add_parser("run")
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--case", required=True)
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--cpus", default="0-3")
    p = commands.add_parser("evaluate")
    p.add_argument("--protocol", type=Path, required=True)
    args = parser.parse_args()
    try:
        return {"freeze": freeze, "run": run, "evaluate": evaluate}[args.command](args) or 0
    except Exception as exc:
        clean = redactor([os.environ.get("OPENAI_API_KEY", "")])
        print(clean(json.dumps({"error": type(exc).__name__, "message": str(exc)})), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
