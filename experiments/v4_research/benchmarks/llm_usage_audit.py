"""Audit primary live-API metadata, including aborted runs and early probes.

Usage:
    python benchmarks/llm_usage_audit.py --output validation/llm_usage_audit.json

Discovery is limited to benchmarks/work, benchmarks/full_public_work,
benchmarks/release_full_public_work, live validation event streams, and
validation/opencode_probe_qwen.json. Summaries, reference projects, snapshots,
archives, datasets and labels are never read.
Response text is neither printed nor copied into the report. Output tokens from
JSON/schema failures still count; absent usage stays unknown. Legacy streams
without request events and the standalone probe have separate attempt counters.
No production imports, API calls, credentials or training.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile


ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = {"reference", "references", "baseline_source", "frozen_source", "frozen_llm_source",
            "snapshot", "snapshots", "archive", "archives", "sealed", "fixture", "fixtures", "synthetic"}
TOKEN_FIELDS = ("input_tokens_including_cache", "uncached_input_tokens", "output_tokens",
                "cache_read_input_tokens", "cache_creation_input_tokens")
STREAM_PATTERNS = (
    "benchmarks/work/*/*/frankenml_runs/*/llm_events.jsonl",
    "benchmarks/full_public_work/*/*/frankenml_runs/*/llm_events.jsonl",
    "benchmarks/release_full_public_work/*/*/frankenml_runs/*/llm_events.jsonl",
    "validation/**/llm_events.jsonl",
)


def count(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0 else None


def problem(kind, **metadata):
    return {"kind": kind, **metadata}


def metadata_identity(path, root, overrides):
    parts = path.relative_to(root).parts
    if parts[:2] == ("benchmarks", "release_full_public_work"):
        task, tag = parts[2], parts[3]
        match = re.match(r"llm(\d+)(?:_|$)", tag) or re.search(r"(?:^|_)v(\d+)(?:_|$)", tag)
        stage = f"release_full_public_v{match.group(1)}" if match else "release_full_public"
    elif parts[:2] == ("benchmarks", "full_public_work"):
        task, tag, stage = parts[2], parts[3], "full_public"
    elif parts[:2] == ("benchmarks", "work"):
        task, tag = parts[2], parts[3]
        match = re.match(r"llm(\d+)(?:_|$)", tag) or re.search(r"(?:^|_)v(\d+)(?:_|$)", tag)
        stage = ("pilot" if tag.startswith("pilot") else
                 "primary_v1_aborted" if tag in {"llm_offline", "llm_legacy", "llm_adaptive"} else
                 f"primary_v{match.group(1)}" if match else "primary_unspecified")
    elif path.name == "opencode_probe_qwen.json":
        task, tag, stage = None, "opencode_probe_qwen", "initial_probe"
    else:
        task = next((value for value in parts if value in {"regression", "classification"}), None)
        tag = parts[1] if len(parts) > 1 else "validation"
        stage = "initial_planner_smoke" if tag == "live_planner_smoke" else "live_validation"
    return {"stage": overrides.get(tag, stage), "tag": tag, "task": task,
            "run_directory": str(path.parent.relative_to(root)), "source": str(path.relative_to(root))}


def discover(root):
    paths = []
    for pattern in STREAM_PATTERNS:
        paths.extend(root.glob(pattern))
    probe = root / "validation" / "opencode_probe_qwen.json"
    if probe.is_file():
        paths.append(probe)
    return sorted({path.resolve() for path in paths if path.is_file()
                   and path.resolve().is_relative_to(root)
                   and not any(part.lower() in EXCLUDED or part.lower().startswith(("fixture_", "snapshot_", "archive_"))
                               for part in path.relative_to(root).parts)})


def usage_metadata(raw, api_format):
    usage = raw if isinstance(raw, dict) else {}
    if api_format is None:
        api_format = "anthropic_messages" if "input_tokens" in usage else "chat_completions" if "prompt_tokens" in usage else None
    output = count(usage.get("output_tokens", usage.get("completion_tokens")))
    cache_read = cache_write = uncached = total = None
    complete_input = False
    not_applicable = []
    if api_format == "anthropic_messages":
        uncached = count(usage.get("input_tokens"))
        cache_read, cache_write = count(usage.get("cache_read_input_tokens")), count(usage.get("cache_creation_input_tokens"))
        inputs = (uncached, cache_read, cache_write)
        total = sum(value for value in inputs if value is not None) if any(value is not None for value in inputs) else None
        complete_input = all(value is not None for value in inputs)
    elif api_format == "chat_completions":
        total = count(usage.get("prompt_tokens", usage.get("input_tokens")))
        details = usage.get("prompt_tokens_details") or {}
        cache_read = count(details.get("cached_tokens")) if isinstance(details, dict) else None
        if total is not None and cache_read is not None and cache_read <= total:
            uncached = total - cache_read
        complete_input = total is not None
        not_applicable = ["cache_creation_input_tokens"]
    return {"api_format": api_format, "input_tokens_including_cache": total,
            "uncached_input_tokens": uncached, "output_tokens": output,
            "cache_read_input_tokens": cache_read, "cache_creation_input_tokens": cache_write,
            "input_total_complete": complete_input, "complete_usage": complete_input and output is not None,
            "not_applicable_fields": not_applicable}


def error_category(event):
    # Inspect only a bounded diagnostic string; never emit its content.
    error = str(event.get("error", ""))[:2500].lower()
    if "response schema" in error or "schema mismatch" in error:
        return "schema_error"
    if "no valid json" in error or "jsondecodeerror" in error or "unterminated string" in error:
        return "json_parse_error"
    if any(value in error for value in ("timed out", "timeout", "deadline")):
        return "timeout"
    status = count(event.get("http_status"))
    if status is not None and status >= 300:
        return "http_error"
    return "other_error" if event.get("status") == "error" or event.get("event") == "error" else None


def summarize_attempt(request, response, configuration, *, request_line=None, response_line=None, probe=False):
    info = request or response or {}
    response = response or {}
    api_format = info.get("api_format") or response.get("api_format") or configuration.get("api_format")
    usage = usage_metadata(response.get("usage"), api_format)
    category = error_category(response) if response else None
    status = response.get("status")
    http_status = count(response.get("http_status"))
    http_success, evidence = None, "no_confirmed_http_outcome"
    if http_status is not None:
        http_success, evidence = 200 <= http_status < 300, "explicit_http_status"
    elif status == "ok":
        http_success, evidence = True, "successful_application_response"
    elif any(usage[field] is not None for field in TOKEN_FIELDS) or response.get("response_model") or response.get("response_id"):
        http_success, evidence = True, "decoded_provider_metadata_after_successful_http_open"
    elif category in {"schema_error", "json_parse_error"}:
        http_success, evidence = True, "application_parser_reached_after_provider_response_decode"
    parsed = (True if status == "ok" or category == "schema_error" else False if category == "json_parse_error" else None)
    schema_valid = (True if status == "ok" else False if category == "schema_error" else None)
    requested_cap = count(info.get("requested_output_tokens", response.get("requested_output_tokens")))
    charge, charge_basis = None, "unresolved_attempt_no_recorded_charge"
    if probe:
        charge_basis, parsed, schema_valid = "standalone_probe_not_an_agent_budget", None, None
    elif response:
        charge = usage["output_tokens"] if usage["output_tokens"] is not None else requested_cap
        charge_basis = "observed_output_tokens" if usage["output_tokens"] is not None else "requested_cap_for_outcome_with_missing_output_usage"
    return {"call": info.get("call"), "purpose": info.get("purpose", "probe" if probe else "unknown"),
            "retry": info.get("retry"), "request_line": request_line, "response_line": response_line,
            "request_event_observed": request is not None, "response_event_observed": bool(response),
            "response_only_legacy_attempt": request is None and bool(response) and not probe,
            "standalone_probe": probe, "request_sha256": info.get("request_sha256"),
            "request_time_unix": number(info.get("time")) if request is not None else None,
            "response_time_unix": number(response.get("time")),
            "requested_model": info.get("model_requested", configuration.get("model")),
            "response_model": response.get("response_model"), "api_format": usage["api_format"],
            "requested_output_tokens": requested_cap, "outcome": status or "unresolved",
            "http_success": http_success, "http_success_evidence": evidence, "http_status": http_status,
            "application_json_parsed": parsed, "schema_valid": schema_valid, "schema_not_applicable": probe,
            "error_category": category, "stop_reason": response.get("stop_reason"),
            "elapsed_seconds_observed": number(response.get("elapsed_seconds")), "usage": usage,
            "recorded_usage_complete": response.get("usage_complete"),
            "agent_output_budget_charge_reconstructed": charge, "charge_basis": charge_basis,
            "unresolved_requested_output_cap": requested_cap if not response and not probe else None}


def read_event_stream(raw):
    attempts, pending, issues = [], defaultdict(list), []
    completed_outcomes = {}
    configuration, segment, requests, last_call = {}, 0, 0, 0
    sessions = set()
    for line_number, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except (ValueError, UnicodeError):
            issues.append(problem("invalid_or_truncated_json_line", line=line_number))
            continue
        if not isinstance(event, dict):
            issues.append(problem("non_object_event", line=line_number))
            continue
        kind = event.get("event")
        if kind == "configuration":
            configuration, segment, last_call = event, segment + 1, 0
            if isinstance(event.get("session_id"), str):
                sessions.add(event["session_id"])
            continue
        if kind not in {"request", "response", "error"}:
            continue
        call = count(event.get("call"))
        if call is None:
            issues.append(problem("missing_numeric_call_id", line=line_number))
        key = (segment, call)
        if kind == "request":
            requests += 1
            if call is not None and call <= last_call:
                issues.append(problem("nonincreasing_request_call", line=line_number, call=call))
            last_call = call if call is not None else last_call
            item = {"request": event, "response": None, "configuration": configuration,
                    "request_line": line_number, "response_line": None, "segment": segment}
            pending[key].append(len(attempts))
            attempts.append(item)
            continue
        matched = next((index for index in pending.get(key, []) if attempts[index]["response"] is None), None)
        if matched is None and call is not None and key in completed_outcomes:
            identical = event == completed_outcomes[key]
            issues.append(problem("duplicate_response_excluded" if identical else "conflicting_outcome_for_same_call",
                                  line=line_number, call=call))
            continue
        if matched is None:
            attempts.append({"request": None, "response": event, "configuration": configuration,
                             "request_line": None, "response_line": line_number, "segment": segment})
            issues.append(problem("response_without_request_event", line=line_number, call=call))
        else:
            item = attempts[matched]
            for field in ("purpose", "retry", "request_sha256", "requested_output_tokens", "api_format"):
                if field in item["request"] and field in event and item["request"][field] != event[field]:
                    issues.append(problem("request_response_metadata_mismatch", line=line_number, call=call, field=field))
            item["response"], item["response_line"] = event, line_number
        completed_outcomes[key] = event
    result = []
    for item in attempts:
        if item["response"] is None:
            issues.append(problem("request_without_outcome", line=item["request_line"], call=item["request"].get("call")))
        view = summarize_attempt(item["request"], item["response"], item["configuration"],
                                 request_line=item["request_line"], response_line=item["response_line"])
        view["configuration_segment"] = item["segment"]
        if view["recorded_usage_complete"] is True and not view["usage"]["complete_usage"]:
            issues.append(problem("recorded_complete_usage_has_missing_categories", call=view["call"]))
        result.append(view)
    return result, issues, {"configuration_count": segment, "session_ids": sorted(sessions),
                            "request_event_count": requests,
                            "format": "legacy_response_only" if requests == 0 and result else "request_response"}


def read_probe(raw):
    probe = json.loads(raw)
    if not isinstance(probe, dict) or not isinstance(probe.get("response"), dict):
        raise ValueError("Standalone probe lacks a recorded provider response object")
    response = probe["response"]
    outcome = {"status": probe.get("status"), "http_status": probe.get("http_status"),
               "usage": response.get("usage"), "response_model": response.get("model"),
               "stop_reason": response.get("stop_reason"), "elapsed_seconds": probe.get("wall_seconds"),
               "api_format": "anthropic_messages", "purpose": "probe", "model_requested": probe.get("model")}
    return [summarize_attempt(None, outcome, {"model": probe.get("model")}, probe=True)], [], {"format": "standalone_probe", "request_event_count": 0}


def aggregate(attempts):
    tokens = {}
    for field in TOKEN_FIELDS:
        applicable = [row for row in attempts if field not in row["usage"]["not_applicable_fields"]]
        observed = [row["usage"][field] for row in applicable if row["usage"][field] is not None]
        partial = sum(field == "input_tokens_including_cache" and row["usage"][field] is not None
                      and not row["usage"]["input_total_complete"] for row in applicable)
        tokens[field] = {"observed_sum": sum(observed) if observed or not applicable else None,
                         "attempts_with_observation": len(observed), "unknown_attempts": len(applicable) - len(observed),
                         "partially_observed_attempts": partial, "not_applicable_attempts": len(attempts) - len(applicable),
                         "total_is_exact_for_included_attempts": len(observed) == len(applicable) and partial == 0}
    charged = [row["agent_output_budget_charge_reconstructed"] for row in attempts
               if row["agent_output_budget_charge_reconstructed"] is not None]
    unknown_charge = sum(not row["standalone_probe"] and row["agent_output_budget_charge_reconstructed"] is None for row in attempts)
    return {
        "attempts_reconstructed_minimum": len(attempts),
        "request_events": sum(row["request_event_observed"] for row in attempts),
        "response_only_legacy_attempts": sum(row["response_only_legacy_attempt"] for row in attempts),
        "standalone_probe_attempts": sum(row["standalone_probe"] for row in attempts),
        "response_outcomes_observed": sum(row["response_event_observed"] for row in attempts),
        "unresolved_request_attempts": sum(not row["response_event_observed"] for row in attempts),
        "http_successes_confirmed": sum(row["http_success"] is True for row in attempts),
        "http_failures_confirmed": sum(row["http_success"] is False for row in attempts),
        "http_outcome_unknown_attempts": sum(row["http_success"] is None for row in attempts),
        "application_json_parsed_confirmed": sum(row["application_json_parsed"] is True for row in attempts),
        "schema_valid_responses": sum(row["schema_valid"] is True for row in attempts),
        "schema_errors": sum(row["error_category"] == "schema_error" for row in attempts),
        "json_parse_errors": sum(row["error_category"] == "json_parse_error" for row in attempts),
        "schema_not_applicable_attempts": sum(row["schema_not_applicable"] for row in attempts),
        "errors_by_category": dict(Counter(row["error_category"] for row in attempts if row["error_category"])),
        "unknown_or_partial_usage_attempts": sum(not row["usage"]["complete_usage"] for row in attempts),
        "tokens": tokens,
        "agent_output_budget_charged_reconstructed": {"observed_or_policy_reconstructed_sum": sum(charged) if charged or not unknown_charge else None,
            "attempts_with_known_charge": len(charged), "unknown_charge_attempts": unknown_charge,
            "not_applicable_standalone_probes": sum(row["standalone_probe"] for row in attempts),
            "requested_cap_charge_for_missing_output_usage": sum(row["agent_output_budget_charge_reconstructed"] or 0 for row in attempts
                if row["charge_basis"] == "requested_cap_for_outcome_with_missing_output_usage"),
            "unresolved_request_output_caps_observed": sum(row["unresolved_requested_output_cap"] or 0 for row in attempts)},
        "api_elapsed_seconds_observed": sum(row["elapsed_seconds_observed"] or 0 for row in attempts),
        "purpose_counts": dict(Counter(str(row["purpose"]) for row in attempts)),
    }


def audit(root=ROOT, stage_overrides=None, include_stages=None):
    root = Path(root).resolve()
    runs, sources, duplicate_sources, first_digest, all_issues = [], {}, [], {}, []
    for path in discover(root):
        identity = metadata_identity(path, root, stage_overrides or {})
        if include_stages and identity["stage"] not in include_stages:
            continue
        before = path.stat()
        raw = path.read_bytes()
        after = path.stat()
        digest = hashlib.sha256(raw).hexdigest()
        sources[identity["source"]] = digest
        if digest in first_digest:
            duplicate_sources.append({"source": identity["source"], "same_bytes_as": first_digest[digest], "sha256": digest})
            continue
        first_digest[digest] = identity["source"]
        attempts, issues, stream = read_probe(raw) if path.name == "opencode_probe_qwen.json" else read_event_stream(raw)
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            issues.append(problem("source_changed_while_reading_snapshot"))
        all_issues.extend({"source": identity["source"], **issue} for issue in issues)
        runs.append({**identity, "source_sha256": digest, "stream": stream,
                     "statistics": aggregate(attempts), "attempts": attempts, "inconsistencies": issues})
    by_stage = {}
    for stage in sorted({run["stage"] for run in runs}):
        selected = [run for run in runs if run["stage"] == stage]
        by_stage[stage] = {"stream_count": len(selected), "run_directories": [r["run_directory"] for r in selected],
                           **aggregate([a for run in selected for a in run["attempts"]])}
    return {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(), "project_root": str(root),
            "scope": "primary_live_api_metadata_snapshot_including_aborted_runs", "sources_sha256": sources,
            "analyzer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "discovery_patterns": [*STREAM_PATTERNS, "validation/opencode_probe_qwen.json"],
            "source_stream_count": len(runs), "duplicates_excluded": duplicate_sources,
            "stage_overrides": stage_overrides or {}, "included_stages": sorted(include_stages) if include_stages else "all_discovered",
            "totals": aggregate([a for run in runs for a in run["attempts"]]), "by_stage": by_stage, "runs": runs,
            "inconsistent_streams": sorted({issue["source"] for issue in all_issues}), "inconsistencies": all_issues,
            "notes": [
                "request_events считает только первичные request. Response-only legacy outcomes и standalone probe показаны отдельно; их сумма даёт наблюдаемый минимум попыток, не число успешных экспериментов.",
                "Начальный planner smoke использовал logger без request events. Его два исхода восстанавливаются явно; отсутствие полного run summary не обнуляет API usage.",
                "HTTP success подтверждается статусом либо выполненным декодированием ответа провайдера. Timeout без usage/metadata имеет неизвестный HTTP outcome: ответ мог оборваться после заголовков.",
                "Anthropic input_tokens — категория без cache; input total складывает её и записанные cache read/creation. Chat prompt_tokens уже включает cache read, повторного сложения нет. Отсутствующие поля не подменяются измеренными нулями.",
                "observed_sum — сумма известных полей, при пропусках лишь нижняя граница. Цена и итоговый биллинг неизвестны; ошибки JSON/schema тоже расходуют записанные токены.",
                "Agent charged budget восстановлен по правилу клиента: известный output либо requested cap при завершённом исходе без output usage. Это резерв лимита, не измеренный расход. Pending request не считается уже charged; standalone probe не имел этого agent budget.",
                "Скрипт не читает summary usage, copied reference/snapshot/archive, labels, prediction arrays или key files. Метки стадий выводятся из первичных путей; --stage-map позволяет уточнить тег без изменения счётчиков.",
                "Снимок отражает доступные строки на момент чтения. Повторно запустить после завершения v2/full; отсутствие неизвестного внешнего журнала этим аудитом не доказывается.",
            ]}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Учёт первичных live API events: измеренные токены, неизвестный usage и charged budget отдельно; без API/обучения/labels.")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", required=True, type=Path, help="Новый итоговый JSON, не исходный журнал")
    parser.add_argument("--stage-map", action="append", default=[], metavar="TAG=STAGE", help="Уточнить подпись стадии для тега запуска")
    parser.add_argument("--include-stage", action="append", help="Опциональный фильтр стадии; повторить для исторического снимка")
    args = parser.parse_args(argv)
    overrides = {}
    for entry in args.stage_map:
        tag, separator, stage = entry.partition("=")
        if not separator or not tag or not stage or tag in overrides:
            parser.error("Нужен уникальный --stage-map TAG=STAGE")
        overrides[tag] = stage
    try:
        result = audit(args.root, overrides, args.include_stage)
        output = args.output.resolve()
        if output.suffix.lower() != ".json" or any(output == args.root.resolve() / source for source in result["sources_sha256"]):
            raise ValueError("Output должен быть отдельным .json, не исходным evidence")
        output.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=".llm-usage-audit-", dir=output.parent)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
            os.replace(temporary, output)
        finally:
            Path(temporary).unlink(missing_ok=True)
        totals = result["totals"]
        print(json.dumps({"output": str(output), "attempts_minimum": totals["attempts_reconstructed_minimum"],
                          "request_events": totals["request_events"], "legacy_response_only": totals["response_only_legacy_attempts"],
                          "standalone_probes": totals["standalone_probe_attempts"], "http_successes_confirmed": totals["http_successes_confirmed"],
                          "output_tokens_observed": totals["tokens"]["output_tokens"]["observed_sum"],
                          "unknown_usage_attempts": totals["unknown_or_partial_usage_attempts"],
                          "inconsistent_streams": len(result["inconsistent_streams"])}, ensure_ascii=False))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, f"Usage audit failed: {type(exc).__name__}. Check source metadata and output path.\n")


if __name__ == "__main__":
    main()
