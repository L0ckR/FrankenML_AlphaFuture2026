"""Additive, JSON-only consumer for V33 secondary temporal-history facts.

The exact submitted ZIP supplies the projection/verification implementation.
An independently pinned historical reader first checks saved recipe pairs,
physical split identities and paired arithmetic. Its raw result is retained.
This narrow supplement never qualifies a live run, repairs an LLM/code audit,
changes old receipts, reads predictions/labels, or executes a model/provider.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import zipfile

READER_SHA256 = "62cbf3a22f1c9e1b67a3cf5e6f264662a5ce07ae8552c0fc8b50415de49203b5"
SCOPE = "secondary diagnostic facts only; whole-run/live/repair/selected-ancestry qualification is not performed"


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def exact(a, b):
    return canonical(a) == canonical(b)


def strict_json(text):
    def pairs(items):
        out = {}
        for key, value in items:
            if key in out:
                raise ValueError("duplicate JSON key")
            out[key] = value
        return out
    def number(text):
        value = float(text)
        if not math.isfinite(value):
            raise ValueError("nonfinite JSON number")
        return value
    def constant(text):
        raise ValueError("nonfinite JSON constant")
    return json.loads(text, object_pairs_hook=pairs, parse_float=number, parse_constant=constant)


@contextlib.contextmanager
def archive_modules(archive, expected_sha256):
    """Import only from a validated flat archive, never mutable repository src."""
    archive = Path(archive).resolve()
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256 or "") or file_sha(archive) != expected_sha256:
        raise ValueError("archive SHA256 mismatch")
    with tempfile.TemporaryDirectory(prefix="v33_fact_audit_") as temporary:
        root = Path(temporary)
        with zipfile.ZipFile(archive) as zipped:
            names = zipped.namelist()
            if len(set(names)) != len(names) or any(not re.fullmatch(r"[A-Za-z0-9_]+\.py", n) for n in names):
                raise ValueError("archive must contain unique flat Python files")
            if sum(row.file_size for row in zipped.infolist()) > 32 * 1024 * 1024:
                raise ValueError("archive exceeds metadata-audit source size limit")
            zipped.extractall(root)
        saved = {name: module for name, module in sys.modules.items() if name.startswith("frankenml_")}
        for name in saved:
            del sys.modules[name]
        sys.path.insert(0, str(root))
        previous_bytecode = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        try:
            memory = importlib.import_module("frankenml_evidence_memory")
            planner = importlib.import_module("frankenml_llm")
            yield memory, planner
        finally:
            sys.dont_write_bytecode = previous_bytecode
            sys.path.remove(str(root))
            for name in list(sys.modules):
                if name.startswith("frankenml_"):
                    del sys.modules[name]
            sys.modules.update(saved)


def pinned_reader(path):
    path = Path(path).resolve()
    if file_sha(path) != READER_SHA256:
        raise ValueError("independent research reader SHA256 mismatch")
    spec = importlib.util.spec_from_file_location("v33_pinned_research_reader", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def unique(rows, key, kind, errors):
    out = {}
    for row in rows:
        identifier = row.get(key) if isinstance(row, dict) else None
        if identifier is None or identifier in out:
            errors.append({"reason": "duplicate_or_missing_" + kind, "identifier": identifier})
        else:
            out[identifier] = row
    return out


def pair_ancestry(result, trials):
    """Do not let valid physical fits conceal missing/cyclic recipe ancestry.

    This verifies the saved references only. LLM/code/repair intent replay is a
    separate required whole-run audit, deliberately not waived by this module.
    """
    errors, visited, active = [], set(), set()
    def visit(identifier):
        if identifier in active:
            errors.append({"reason": "recipe_ancestry_cycle", "trial_id": identifier})
            return
        if identifier in visited:
            return
        visited.add(identifier)
        row = trials.get(identifier)
        if row is None:
            errors.append({"reason": "missing_recipe_ancestor", "trial_id": identifier})
            return
        active.add(identifier)
        candidate = row.get("candidate") or {}
        parents = [candidate.get("parent_id"), *candidate.get("reference_ids", [])]
        parents += [member.get("trial_id") for member in (candidate.get("ensemble") or {}).get("members", [])]
        for parent in parents:
            if parent is not None:
                if not isinstance(parent, str) or not parent:
                    errors.append({"reason": "invalid_recipe_ancestor", "trial_id": identifier})
                else:
                    visit(parent)
        active.remove(identifier)
    action = result.get("action") or {}
    for identifier in (action.get("trial_id"), action.get("baseline_trial_id")):
        visit(identifier)
    return {"passed": not errors, "errors": errors, "trial_ids": sorted(str(v) for v in visited)}


def audit_records(trials, events, results, fits, *, reader, memory, planner, mode="adaptive"):
    """Pure replay seam; CLI always supplies exact archive and pinned reader."""
    errors = []
    raw = reader.audit_research(trials, events, results, fits, mode)
    trial_map = unique(trials, "trial_id", "trial", errors)
    result_map = unique(results, "trial_id", "result", errors)
    unique(fits, "trial_id", "physical_fit", errors)
    requests = unique([r for r in events if r.get("event") == "request"], "call", "request", errors)
    contexts = unique([r for r in events if r.get("event") == "request_context"], "call", "request_context", errors)
    verified = set(raw.get("verified_result_ids", []))
    ancestry = {rid: pair_ancestry(row, trial_map) for rid, row in result_map.items()
                if row.get("tool") == "validate_recipe_pair" and rid in verified}
    for rid, proof in ancestry.items():
        for error in proof["errors"]:
            errors.append({"result_id": rid, **error})
    verified = {rid for rid in verified if rid in ancestry and ancestry[rid]["passed"]}
    proofs, inspected = [], 0
    for call in requests.keys() | contexts.keys():
        request, context = requests.get(call), contexts.get(call)
        if request is None or context is None:
            errors.append({"reason": "request_context_pair_missing", "call": call})
            continue
        payload = context.get("payload")
        if not isinstance(payload, dict):
            errors.append({"reason": "invalid_request_payload", "call": call})
            continue
        # This is precisely the production wire serialization, not sorted JSON.
        wire = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        digest = hashlib.sha256(wire.encode()).hexdigest()
        if (digest != request.get("payload_sha256") or digest != context.get("payload_sha256")
                or request.get("purpose") != context.get("purpose")):
            errors.append({"reason": "request_context_binding_mismatch", "call": call})
            continue
        if not exact(request.get("evidence_summary"), planner.request_evidence_summary(payload)):
            errors.append({"reason": "delivered_summary_mismatch", "call": call})
            continue
        visible = unique(payload.get("research_results", []), "trial_id", "visible_result", errors)
        facts = unique(payload.get("observed_facts", []), "fact_id", "visible_fact", errors)
        for fact_id, fact in facts.items():
            if ":secondary." not in fact_id:
                # The historical physical-fit namespace must not be accepted
                # merely because a source record with that ID exists on disk.
                if fact_id.startswith("research_") and ":temporal_history." in fact_id:
                    errors.append({"reason": "old_unowned_secondary_namespace", "call": call, "fact_id": fact_id})
                continue
            inspected += 1
            rid = fact_id.partition(":")[0]
            proof = memory.verify_secondary_history_fact(fact, visible.get(rid), result_map.get(rid), fits, verified)
            if proof.get("passed") is True:
                proofs.append({"call": call, **proof, "payload_sha256": digest})
            else:
                errors.append({"call": call, "fact_id": fact_id, **proof})
    proven = {(r["call"], r["fact_id"]) for r in proofs}
    # Preserve the raw historical verdict. A new namespace may be acknowledged
    # only for an exact fact independently proven above, never as a broad
    # waiver of missing source, recipe, split, repair or selected ancestry.
    supported, remaining = [], []
    for error in raw.get("errors", []):
        if (error.get("reason") == "research_fact_source_mismatch"
                and (error.get("call"), error.get("fact_id")) in proven):
            supported.append(error)
        else:
            remaining.append(error)
    return {"schema_version": 1, "scope": SCOPE, "full_live_qualification_performed": False,
        "secondary_fact_integrity": {"passed": not errors, "errors": errors,
            "inspected_fact_occurrences": inspected, "verified_fact_occurrences": len(proofs), "proofs": proofs},
        "independent_pair_ancestry": ancestry, "raw_legacy_research_audit": raw,
        "new_namespace_errors_independently_resolved": supported,
        "remaining_legacy_research_errors": remaining,
        "research_replay_passed": not errors and not remaining,
        "historical_verdict_modified": False}


def audit_work(work, archive, expected_sha256, reader_path):
    work = Path(work).resolve()
    hashes = {}
    def read(path, lines=False):
        path = Path(path).resolve()
        if not path.is_relative_to(work) or path.suffix not in {".json", ".jsonl"}:
            raise ValueError("unsafe evidence path")
        hashes[str(path)] = file_sha(path)
        text = path.read_text(encoding="utf-8")
        return [strict_json(line) for line in text.splitlines() if line.strip()] if lines else strict_json(text)
    trials = read(work / "trials.json")
    results = read(work / "research_results.json")
    events = read(work / "llm_events.jsonl", lines=True)
    fits = [read(path) for path in sorted(work.glob("research_fits/*/evidence.json"))]
    reader = pinned_reader(reader_path)
    with archive_modules(archive, expected_sha256) as (memory, planner):
        report = audit_records(trials, events, results, fits, reader=reader, memory=memory, planner=planner)
    report.update(archive={"path": str(Path(archive).resolve()), "sha256": expected_sha256},
        independent_reader={"path": str(Path(reader_path).resolve()), "sha256": READER_SHA256},
        verifier={"path": str(Path(__file__).resolve()), "sha256": file_sha(__file__)},
        source_sha256=hashes, work=str(work))
    if any(file_sha(path) != digest for path, digest in hashes.items()):
        raise ValueError("evidence changed during read-only audit")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--reader", required=True, help="Pinned scripts/v19_benchmark_adapter.py")
    parser.add_argument("--output", required=True, help="New additive JSON; must not exist or lie inside work")
    args = parser.parse_args(argv)
    output, work = Path(args.output).resolve(), Path(args.work).resolve()
    if output.is_relative_to(work) or output.exists():
        raise ValueError("output must be new and outside original work artifacts")
    report = audit_work(work, args.archive, args.expected_sha256, args.reader)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"output": str(output), "secondary_fact_integrity": report["secondary_fact_integrity"]["passed"],
        "research_replay_passed": report["research_replay_passed"], "full_live_qualification_performed": False}))
    return 0 if report["research_replay_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
