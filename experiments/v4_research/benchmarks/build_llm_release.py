"""Build a separately identified v3 solver from the immutable v2 research code.

No training, network request, or metric scoring is performed. A build requires
both committed v2 selection stages and the successful six-run verifier. The
builder changes only the reviewed final-only engine guard and selected defaults;
all historical code and evidence remain byte-for-byte untouched.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SERIES = "llm_comparison_v2"
SOURCE_NAME = "benchmarks/release_source_v3"
BUILD_NAME = "validation/release_build_v3.json"
PATCH_NAME = "validation/release_source_v3.patch"
GUARD_NAME = "validation/release_guard_v3"
COMPATIBILITY_NAME = "validation/platform_compatibility_v3"
OFFICIAL_REQUIREMENTS = "reference/requirements_official.txt"
OFFICIAL_REQUIREMENTS_SHA256 = "9173b0388532fbd2a709e4f4b3029e3b9ccab685fce43a85261ffa1ba95efbe6"
VARIANTS = ("offline", "legacy", "adaptive")
ALLOWED_ENGINE = {"Engine.select", "Engine._ensemble_selection", "Engine._incumbent_selection"}
PRIMARY_CHECKS = {
    "source_protocol_harness_frozen", "reference_hashes_and_class_alignment",
    "original_evidence_hashes", "six_completed_runs_resources_splits_and_request_counts",
    "all_successful_trial_metrics", "six_selected_inner_metrics",
    "six_development_outer_metrics", "both_selection_stages_preserved",
}
INFRA_OVERRIDES = {
    "FRANKEN_MEMORY_MB": "6500",
    "FRANKEN_LLM_API_FORMAT": "anthropic_messages",
    "FRANKEN_LLM_THINKING": "disabled",
    "FRANKEN_LLM_USE_ENV_PROXY": "1",
}
RESEARCH_PROVIDER = {
    "model_requested": "qwen3.8-max",
    "base_url": "https://opencode.ai/inference/go/anthropic/v1",
    "api_format": "anthropic_messages", "thinking_mode": "disabled",
    "use_env_proxy": True,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def local(value, root=ROOT):
    root = Path(root).resolve()
    path = Path(value)
    path = (root / path).resolve() if not path.is_absolute() else path.resolve()
    require(path.is_relative_to(root), "Artifact path escapes the research project")
    return path


def relative(value, root=ROOT):
    return local(value, root).relative_to(Path(root).resolve()).as_posix()


def read_json(value, root=ROOT):
    return json.loads(local(value, root).read_text(encoding="utf-8"))


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def core_files(directory):
    directory = Path(directory)
    files = sorted([directory / "solution.py", *(directory / "frankenml").glob("*.py")])
    require(len(files) > 1 and all(path.is_file() and not path.is_symlink() for path in files),
            "Incomplete or linked core source inventory")
    return files


def source_hash(directory):
    result = hashlib.sha256()
    for path in core_files(directory):
        result.update(path.name.encode())
        result.update(path.read_bytes())
    return result.hexdigest()


def asset_map(directory):
    directory = Path(directory)
    files = [*core_files(directory), directory / "requirements.txt"]
    require(all(path.is_file() and not path.is_symlink() for path in files), "Source asset is missing or linked")
    return {path.relative_to(directory).as_posix(): path.read_bytes() for path in files}


def exact_snapshot(directory, expected):
    directory = Path(directory)
    actual = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}
    require(actual == set(expected), "Source snapshot has missing or unexpected assets")
    require(all((directory / name).read_bytes() == data for name, data in expected.items()),
            "Source snapshot bytes differ from the committed source")


def atomic_json(path, value, *, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive:
        require(not path.exists(), "An immutable build artifact already exists")
    data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    descriptor, temporary = tempfile.mkstemp(prefix="release-metadata-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(data)
        if exclusive:
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def mode(variant):
    require(variant in VARIANTS, "Unknown release variant")
    return {"llm_enabled": variant != "offline",
            "loop": "adaptive" if variant == "adaptive" else "legacy",
            "features_enabled": variant != "offline"}


def intended_defaults(variant):
    selected = mode(variant)
    return {
        "config": {"seconds": 10620, "threads": 8, "memory_mb_requested": 26000,
                   "seed": 2026, "policy": "portfolio", "max_trials": 36,
                   "ensemble": True, "refit": True, "llm": selected["llm_enabled"],
                   "llm_loop": selected["loop"], "llm_features": selected["features_enabled"],
                   "llm_api_format": "chat_completions", "trial_seconds": 720, "max_models": 3},
        "planner": {"max_calls": 8, "max_output_tokens": 18000,
                    "loop": selected["loop"], "features_enabled": selected["features_enabled"],
                    "api_format": "chat_completions", "thinking_mode": "default", "proxy_enabled": False},
        "platform_command": ["python", "solution.py", "task.md"],
        "platform_environment_contract": ["OPENAI_API_KEY", "OPENAI_MODEL", "OPENAI_BASE_URL"],
        "custom_environment_required_for_selected_mode": False,
    }


def primary_commitments(series=DEFAULT_SERIES, verification="validation/llm_results_verification.json", root=ROOT):
    """Validate already committed metadata, without opening reference arrays."""
    root = Path(root).resolve()
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", series), "Invalid series name")
    protocol_name = f"validation/protocol_{series}.json"
    inner_name = f"benchmarks/{series}_inner_comparison.json"
    development_name = f"benchmarks/{series}_development_comparison.json"
    protocol, inner, development = [read_json(name, root) for name in
                                    (protocol_name, inner_name, development_name)]
    base = source_hash(root)
    require(protocol.get("status") == "source_and_protocol_frozen", "V2 protocol is not frozen")
    require(protocol.get("source_sha256") == base, "The immutable v2 root source changed")
    snapshot = local(protocol["source_snapshot"], root)
    exact_snapshot(snapshot, asset_map(root))
    require(source_hash(snapshot) == base, "The immutable v2 snapshot source differs")
    require(digest(root / "benchmarks/llm_benchmark.py") == protocol["harness_sha256"],
            "The immutable v2 primary harness changed")
    require(digest(root / "docs/llm_protocol.md") == protocol["protocol_document_sha256"],
            "The immutable v2 protocol document changed")
    tags = inner.get("tags", [])
    require(isinstance(tags, list) and len(tags) == len(set(tags)) == 3,
            "Three distinct committed primary tags are required")
    mapping = {}
    for comparison, stage in ((inner, "pre_outer_internal_selection"),
                              (development, "post_outer_development_selection")):
        require(comparison.get("series") == series and comparison.get("source_sha256") == base,
                "The committed comparison belongs to another series/source")
        require(set(comparison.get("tags", [])) == set(tags), "Comparison tags differ")
        require(comparison.get("selection_stage") == stage and comparison.get("independent_test") is False
                and comparison.get("official_score") is False, "Incorrect selection or quality scope")
    require(inner.get("outer_arrays_loaded") is False and development.get("outer_arrays_loaded") is True,
            "Both original selection stages must be retained")
    require(development.get("pre_outer_comparison_sha256") == digest(root / inner_name),
            "The committed pre-outer comparison changed")
    require(development.get("pre_outer_selected_tag") == inner.get("selected_tag")
            and development.get("pre_outer_selected_variant") == inner.get("selected_variant"),
            "The original pre-outer winner was not preserved")
    summary_hashes = {}
    run_count = 0
    for tag in tags:
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", tag), "Invalid primary tag")
        name = f"benchmarks/{tag}_summary.json"
        summary = read_json(name, root)
        require(summary.get("tag") == tag and summary.get("variant") in VARIANTS
                and summary.get("pilot") is False, "An invalid or diagnostic tag entered primary selection")
        require(summary.get("series") == series and summary.get("source_sha256") == base
                and summary.get("harness_sha256") == protocol["harness_sha256"], "Primary summary source differs")
        require(summary.get("common_settings") == protocol["common_settings"], "Primary settings differ")
        require(summary.get("variant_settings") == mode(summary["variant"]), "Primary mode flags differ")
        summary_hashes[name] = digest(root / name)
        require(inner["summary_sha256"].get(tag) == summary_hashes[name], "A primary summary changed after selection")
        rows = summary.get("runs", [])
        require(len(rows) == 2 and {row.get("task") for row in rows} == {"regression", "classification"},
                "Each primary tag must have two completed tasks")
        for row in rows:
            require(row.get("status") == "completed" and row.get("completion_passed") is True
                    and row.get("returncode") == 0 and row.get("harness_timeout") is False,
                    "A primary run did not complete")
            require(row.get("code_sha256") == row.get("code_sha256_after") == base,
                    "A primary run used another solver")
            require(bool(row.get("gates")) and all(value is True for value in row["gates"].values()),
                    "A primary run failed its completion gates")
            run_count += 1
        mapping[tag] = summary["variant"]
    require(set(mapping.values()) == set(VARIANTS), "One fresh common-code run of each variant is required")
    selected = development.get("selected_tag")
    require(selected in mapping and mapping[selected] == development.get("selected_variant"),
            "Development selection is not a committed primary variant")
    candidates = [row for row in development.get("candidates", []) if row.get("tag") == selected]
    require(len(candidates) == 1 and candidates[0].get("selection_eligible") is True,
            "The selected development candidate is not eligible")
    verification_path = local(verification, root)
    verified = read_json(verification_path, root)
    require(verified.get("status") == "passed" and verified.get("ok") is True and verified.get("errors") == [],
            "The independent implementation of the v2 evidence verifier has not passed")
    require(verified.get("source_sha256") == base and verified.get("series") == series
            and set(verified.get("tags", [])) == set(tags) and verified.get("selected_tag") == selected,
            "The v2 verifier covers different source, tags or selection")
    require(verified.get("primary_runs_verified") == 6 and verified.get("selected_inner_scores_verified") == 6
            and verified.get("outer_scores_verified") == 6, "The verifier did not cover all six primary runs")
    checks = verified.get("checks", {})
    require(PRIMARY_CHECKS <= set(checks) and all(value is True for value in checks.values()),
            "The v2 verifier did not pass every required evidence check")
    evidence = {name: digest(root / name) for name in (protocol_name, inner_name, development_name)}
    evidence[relative(verification_path, root)] = digest(verification_path)
    evidence.update(summary_hashes)
    return {
        "series": series, "benchmark_source_sha256": base,
        "benchmark_source_snapshot": relative(snapshot, root), "primary_tags": tags,
        "primary_variants": mapping, "primary_runs_verified": run_count,
        "comparison_harness_sha256": protocol["harness_sha256"],
        "protocol_document_sha256": protocol["protocol_document_sha256"],
        "selected_tag": selected, "selected_variant": mapping[selected],
        "pre_outer_selected_tag": inner["selected_tag"], "pre_outer_selected_variant": inner["selected_variant"],
        "selection_stage": "post_outer_development_selection", "independent_test": False,
        "independent_quality_estimate": None, "official_score": False,
        "verification_path": relative(verification_path, root), "evidence_sha256": evidence,
    }


def _definitions(tree):
    result = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            result[node.name] = node
        elif isinstance(node, ast.ClassDef):
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    result[node.name + "." + child.name] = child
    return result


def _allowed_lines(text, definitions, allowed):
    lines = text.splitlines()
    result = set()
    for name in allowed:
        if name not in definitions:
            continue
        node = definitions[name]
        start = min([node.lineno, *[item.lineno for item in node.decorator_list]]) - 1
        end = node.end_lineno
        while start > 0 and not lines[start - 1].strip():
            start -= 1
        while end < len(lines) and not lines[end].strip():
            end += 1
        result.update(range(start, end))
    return result


def verify_engine_change(original, patched, declared):
    """Require exact byte changes to stay inside the declared final-only methods."""
    require("Engine.select" in declared and set(declared) <= ALLOWED_ENGINE,
            "Engine guard declares unsupported or incomplete changed functions")
    old_tree, new_tree = ast.parse(original), ast.parse(patched)
    old, new = _definitions(old_tree), _definitions(new_tree)
    actual = {name for name in set(old) | set(new)
              if name not in old or name not in new
              or ast.dump(old[name], include_attributes=False) != ast.dump(new[name], include_attributes=False)}
    require(actual == set(declared), "Engine AST changes differ from the reviewed method list")
    for tree in (old_tree, new_tree):
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "Engine":
                node.body = [child for child in node.body
                             if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                             or "Engine." + child.name not in declared]
    require(ast.dump(old_tree, include_attributes=False) == ast.dump(new_tree, include_attributes=False),
            "Engine guard changes code outside its allowed methods")
    old_lines, new_lines = original.splitlines(), patched.splitlines()
    old_allowed, new_allowed = _allowed_lines(original, old, declared), _allowed_lines(patched, new, declared)
    for opcode, a, b, c, d in difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False).get_opcodes():
        if opcode != "equal":
            require(set(range(a, b)) <= old_allowed and set(range(c, d)) <= new_allowed,
                    "Engine guard changed text outside the reviewed method bodies")
    return sorted(actual)


def guard_commitment(base_assets, manifest_name=GUARD_NAME + "/manifest.json", root=ROOT):
    manifest_path = local(manifest_name, root)
    manifest = read_json(manifest_path, root)
    path = manifest_path.parent / "engine.py"
    require(manifest.get("scope") == "final_only_builtin_pool_guard", "Unsupported engine guard scope")
    require(manifest.get("base_source_sha256") == source_hash(root), "Guard was reviewed against another base source")
    require(manifest.get("base_engine_sha256") == hashlib.sha256(base_assets["frankenml/engine.py"]).hexdigest()
            and manifest.get("patched_engine_sha256") == digest(path), "Reviewed guard source bytes changed")
    checks = manifest.get("checks", {})
    require(bool(checks) and all(value is True for value in checks.values()), "Guard checks are missing or failed")
    # Historical absolute paths in the reviewed manifest are provenance only.
    # Resolve its fixed sibling report inside the portable guard directory.
    tests = manifest_path.parent / "fixture_tests.json"
    require(Path(manifest["test_report"]).name == tests.name, "Unexpected guard test report name")
    test_report = read_json(tests, root)
    require((test_report.get("status") == "passed" or test_report.get("passed") is True)
            and test_report.get("api_calls") == 0
            and test_report.get("model_training_runs", test_report.get("training_runs", -1)) == 0
            and test_report.get("failures") == 0 and test_report.get("errors") == 0,
            "Guard regression tests did not pass without API/training")
    require(digest(tests) == manifest["test_report_sha256"], "Reviewed guard tests changed")
    replay = manifest_path.parent / "inner_replay.json"
    require(Path(manifest["replay_report"]).name == replay.name
            and digest(replay) == manifest["replay_report_sha256"], "Reviewed guard replay changed")
    patched = path.read_bytes()
    changed = verify_engine_change(base_assets["frankenml/engine.py"].decode(), patched.decode(),
                                   manifest.get("changed_functions", []))
    return patched, {
        "scope": manifest["scope"], "manifest_path": relative(manifest_path, root),
        "manifest_sha256": digest(manifest_path), "engine_path": relative(path, root),
        "patched_engine_sha256": digest(path), "test_report_path": relative(tests, root),
        "test_report_sha256": digest(tests), "changed_functions": changed,
        "replay_report_path": relative(replay, root), "replay_report_sha256": digest(replay),
        "algorithm_scope": "Final all-origin versus builtin-only pool selection; pre-final search and prompts unchanged",
        "historical_v2_metrics_reassigned_to_release": False,
    }


def compatibility_commitment(base_assets, manifest_name=COMPATIBILITY_NAME + "/manifest.json", root=ROOT):
    manifest_path = local(manifest_name, root)
    manifest = read_json(manifest_path, root)
    require(manifest.get("scope") == "explicit_task_paths_and_output_contract"
            and manifest.get("base_source_sha256") == source_hash(root),
            "Platform compatibility overlay belongs to another source or scope")
    allowed = {"solution.py", "frankenml/data.py", "frankenml/paths.py"}
    rows = manifest.get("files", [])
    require(len(rows) == 3 and {row.get("path") for row in rows} == allowed,
            "Platform overlay must contain only the three reviewed interface assets")
    directory = manifest_path.parent / "overlay"
    inventory = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}
    require(inventory == allowed, "Unexpected platform overlay inventory")
    overlay = {}
    for row in rows:
        name = row["path"]
        path = directory / name
        require(not path.is_symlink(), "Linked platform overlay source is not allowed")
        before = hashlib.sha256(base_assets[name]).hexdigest() if name in base_assets else None
        require(row.get("before_sha256") == before and row.get("after_sha256") == digest(path),
                "Platform overlay changed after its review")
        overlay[name] = path.read_bytes()
        ast.parse(overlay[name].decode(), filename=name)
    checks = manifest.get("checks", {})
    require(bool(checks) and all(value is True for value in checks.values()), "Platform compatibility gates failed")
    tests = manifest_path.parent / "fixture_tests.json"
    require(Path(manifest["test_report"]).name == tests.name
            and digest(tests) == manifest["test_report_sha256"], "Compatibility regression-test commitment changed")
    result = read_json(tests, root)
    require((result.get("status") == "passed" or result.get("passed") is True)
            and result.get("api_calls") == 0
            and result.get("failures") == 0 and result.get("errors") == 0,
            "Compatibility regression tests did not pass without live API")
    patch = manifest_path.parent / "unified_diff.patch"
    require(patch.is_file(), "Reviewed platform compatibility patch is missing")
    return overlay, {
        "scope": manifest["scope"], "manifest_path": relative(manifest_path, root),
        "manifest_sha256": digest(manifest_path), "overlay_directory": relative(directory, root),
        "files": rows, "test_report_path": relative(tests, root), "test_report_sha256": digest(tests),
        "reviewed_patch_path": relative(patch, root), "reviewed_patch_sha256": digest(patch),
    }


def pinned_packages(data):
    packages = {}
    for line in data.decode("utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)(?:\[[A-Za-z0-9_,.-]+\])?==([^\s;]+)", line)
        require(match is not None, "Expected an exact pinned official requirement")
        name = re.sub(r"[-_.]+", "-", match.group(1).casefold())
        require(name not in packages, "Duplicated pinned requirement")
        packages[name] = match.group(2)
    return packages


def requirements_commitment(base_assets, root=ROOT):
    path = local(OFFICIAL_REQUIREMENTS, root)
    data = path.read_bytes()
    require(digest(path) == OFFICIAL_REQUIREMENTS_SHA256 and len(data) == 748,
            "The complete official requirements manifest differs from the verified organizer bytes")
    official = pinned_packages(data)
    declared_used = pinned_packages(base_assets["requirements.txt"])
    require(len(official) == 37 and all(official.get(name) == version for name, version in declared_used.items()),
            "The implementation's used runtime packages do not match the official versions")
    return data, {
        "official_manifest_path": OFFICIAL_REQUIREMENTS, "official_sha256": digest(path),
        "official_bytes": len(data), "official_package_count": len(official),
        "base_subset_sha256": hashlib.sha256(base_assets["requirements.txt"]).hexdigest(),
        "base_subset_package_count": len(declared_used),
        "used_runtime_package_versions": declared_used,
        "versions_changed": False, "complete_manifest_restored": True,
        "included_in_core_source_sha256": False,
    }


def _replace(text, old, new):
    require(text.count(old) == 1, "Frozen default pattern is absent or ambiguous")
    return text.replace(old, new, 1)


def baked_assets(base_assets, engine, variant, compatibility=None, requirements=None):
    selected = mode(variant)
    assets = dict(base_assets)
    assets["frankenml/engine.py"] = engine
    config = assets["frankenml/config.py"].decode()
    replacements = [
        ('    llm: bool = True', '    llm: bool = ' + str(selected["llm_enabled"])),
        ('    llm_loop: str = "adaptive"', '    llm_loop: str = "' + selected["loop"] + '"'),
        ('    llm_features: bool = True', '    llm_features: bool = ' + str(selected["features_enabled"])),
        ('loop = os.environ.get("FRANKEN_LLM_LOOP", "adaptive")',
         'loop = os.environ.get("FRANKEN_LLM_LOOP", "' + selected["loop"] + '")'),
        ('llm=os.environ.get("FRANKEN_LLM", "1") != "0"',
         'llm=os.environ.get("FRANKEN_LLM", "' + str(int(selected["llm_enabled"])) + '") != "0"'),
        ('llm_features=os.environ.get("FRANKEN_LLM_FEATURES", "1") != "0"',
         'llm_features=os.environ.get("FRANKEN_LLM_FEATURES", "' + str(int(selected["features_enabled"])) + '") != "0"'),
    ]
    for old, new in replacements:
        config = _replace(config, old, new)
    assets["frankenml/config.py"] = config.encode()
    client = assets["frankenml/llm.py"].decode()
    replacements = [
        ('self.loop = loop or os.environ.get("FRANKEN_LLM_LOOP", "adaptive")',
         'self.loop = loop or os.environ.get("FRANKEN_LLM_LOOP", "' + selected["loop"] + '")'),
        ('self.features_enabled = (os.environ.get("FRANKEN_LLM_FEATURES", "1") != "0"',
         'self.features_enabled = (os.environ.get("FRANKEN_LLM_FEATURES", "' + str(int(selected["features_enabled"])) + '") != "0"'),
        ('self.max_calls = _env_int("FRANKEN_LLM_MAX_CALLS", 20, 1000)',
         'self.max_calls = _env_int("FRANKEN_LLM_MAX_CALLS", 8, 1000)'),
    ]
    for old, new in replacements:
        client = _replace(client, old, new)
    assets["frankenml/llm.py"] = client.encode()
    if compatibility:
        assets.update(compatibility)
    if requirements is not None:
        assets["requirements.txt"] = requirements
    return assets


def source_patch(before, after):
    chunks = []
    for name in sorted(set(before) | set(after)):
        if before.get(name) != after.get(name):
            chunks.extend(difflib.unified_diff(before.get(name, b"").decode().splitlines(keepends=True),
                                               after.get(name, b"").decode().splitlines(keepends=True),
                                               fromfile="v2/" + name if name in before else "/dev/null",
                                               tofile="v3/" + name if name in after else "/dev/null"))
    return "".join(chunks)


def interface_probe(source, variant, python=sys.executable):
    """Import only stdlib-based configuration/client; socket requests are blocked."""
    source = Path(source).resolve()
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith(("FRANKEN_", "OPENAI_", "ANTHROPIC_"))
                   and key not in {"PYTHONPATH", "PYTHONHOME"}}
    environment.update(OPENAI_API_KEY="synthetic-unused-credential",
                       OPENAI_MODEL="external-organizer-model",
                       OPENAI_BASE_URL="https://organizer.invalid/v1",
                       PYTHONDONTWRITEBYTECODE="1")
    program = r'''
import json, os, socket, tempfile, time, urllib.request
from dataclasses import asdict
from pathlib import Path
def blocked(*args, **kwargs):
    raise AssertionError("Network is disabled in the release interface test")
socket.socket = blocked
socket.create_connection = blocked
from frankenml.config import Config
from frankenml.llm import Planner
c = Config.from_env()
with tempfile.TemporaryDirectory(prefix="release-interface-") as work:
    p = Planner({}, Path(work), time.monotonic() + 10, enabled=c.llm,
                loop=c.llm_loop, features_enabled=c.llm_features, api_format=c.llm_api_format)
    events = [json.loads(line) for line in (Path(work) / "llm_events.jsonl").read_text().splitlines()]
    print(json.dumps({"config": asdict(c), "planner": {
        "max_calls": p.max_calls, "max_output_tokens": p.max_tokens, "loop": p.loop,
        "features_enabled": p.features_enabled, "api_format": p.api_format,
        "thinking_mode": p.thinking_mode, "proxy_enabled": p.use_env_proxy},
        "custom_environment_present": any(k.startswith("FRANKEN_") for k in os.environ),
        "organizer_environment_unchanged": p._model == "external-organizer-model"
          and p._base == "https://organizer.invalid/v1" and p._key == "synthetic-unused-credential",
        "request_events": sum(e.get("event") == "request" for e in events),
        "config_module": __import__("frankenml.config", fromlist=["x"]).__file__,
        "client_module": __import__("frankenml.llm", fromlist=["x"]).__file__}))
'''
    result = subprocess.run([str(python), "-B", "-c", program], cwd=source, env=environment,
                            capture_output=True, text=True, timeout=30, check=False)
    require(result.returncode == 0, "No-network baseline interface import/configuration check failed")
    observed = json.loads(result.stdout)
    defaults = intended_defaults(variant)
    expected_config = {key: value for key, value in defaults["config"].items() if key != "memory_mb_requested"}
    checks = {
        "selected_defaults": all(observed["config"].get(key) == value for key, value in expected_config.items()),
        "planner_limits_and_platform_transport": observed["planner"] == defaults["planner"],
        "memory_respects_environment_cgroup": 512 <= observed["config"].get("memory_mb", 0) <= 26000,
        "no_franken_environment": observed["custom_environment_present"] is False,
        "external_openai_environment_unchanged": observed["organizer_environment_unchanged"] is True,
        "zero_requests": observed["request_events"] == 0,
        "explicit_release_imports": Path(observed["config_module"]).resolve() == source / "frankenml/config.py"
          and Path(observed["client_module"]).resolve() == source / "frankenml/llm.py",
    }
    require(all(checks.values()), "Bare baseline interface/configuration checks failed")
    help_result = subprocess.run([str(python), "-B", str(source / "solution.py"), "--help"],
                                 cwd=source, env=environment, capture_output=True, text=True, timeout=15)
    require(help_result.returncode == 0 and "task" in help_result.stdout, "Platform entrypoint --help failed")
    checks["platform_entrypoint_help"] = True
    return {"status": "passed", "checks": checks, "observed_config": observed["config"],
            "observed_planner": observed["planner"], "api_calls": 0, "training_runs": 0,
            "organizer_api_compatibility_live_tested": False,
            "limitation": "Only the baseline CLI/default/environment contract is checked; no organizer model quality claim"}


def verify_build(build_name=BUILD_NAME, root=ROOT, *, live_interface=False):
    root = Path(root).resolve()
    path = local(build_name, root)
    record = read_json(path, root)
    require(record.get("schema_version") == 1 and record.get("status") == "release_source_frozen",
            "Release source is not committed")
    primary = primary_commitments(record["series"], record["primary"]["verification_path"], root)
    require(record.get("primary") == primary, "V2 selection/source commitments changed after the v3 build")
    base = asset_map(root)
    engine, guard = guard_commitment(base, record["guard"]["manifest_path"], root)
    require(record["guard"] == guard, "The reviewed engine guard changed")
    overlay, compatibility = compatibility_commitment(base, record["compatibility"]["manifest_path"], root)
    require(record["compatibility"] == compatibility, "The reviewed platform compatibility overlay changed")
    official, requirements = requirements_commitment(base, root)
    require(record.get("requirements") == requirements, "Official requirements provenance changed")
    expected = baked_assets(base, engine, primary["selected_variant"], overlay, official)
    source = local(record["release_source"], root)
    require(source != root and source.parent == root / "benchmarks", "Release source must remain separate")
    exact_snapshot(source, expected)
    release_hash = source_hash(source)
    require(record.get("release_source_sha256") == release_hash
            and record.get("benchmark_source_sha256") == primary["benchmark_source_sha256"]
            and release_hash != primary["benchmark_source_sha256"], "Release and v2 provenance are inconsistent")
    require(record.get("actual_code_path") == relative(source / "solution.py", root), "Release entrypoint path differs")
    require(digest(local(record["builder_path"], root)) == record["builder_sha256"],
            "Release builder changed after the committed build")
    require(record.get("defaults") == intended_defaults(primary["selected_variant"]), "Selected baked defaults differ")
    require(record.get("research_infrastructure_overrides") == INFRA_OVERRIDES
            and record.get("research_provider") == RESEARCH_PROVIDER, "Research infrastructure overrides differ")
    patch_path = local(record["patch_path"], root)
    require(patch_path.read_text(encoding="utf-8") == source_patch(base, expected)
            and digest(patch_path) == record["patch_sha256"], "Exact source/configuration patch differs")
    rows = record.get("source_assets", [])
    require({row.get("path") for row in rows} == set(expected) and len(rows) == len(expected) == 20,
            "Release source asset inventory differs")
    for row in rows:
        name = row["path"]
        require(row["base_sha256"] == (hashlib.sha256(base[name]).hexdigest() if name in base else None)
                and row["release_sha256"] == hashlib.sha256(expected[name]).hexdigest()
                and row["bytes"] == len(expected[name])
                and row["changed"] is (base.get(name) != expected[name]), "Source diff evidence differs")
    checks = record.get("checks", {})
    require(bool(checks) and all(value is True for value in checks.values()), "Release build gates failed")
    probe = record.get("baseline_interface_check", {})
    require(probe.get("status") == "passed" and bool(probe.get("checks"))
            and all(value is True for value in probe["checks"].values()), "Baseline interface check did not pass")
    if live_interface:
        interface_probe(source, primary["selected_variant"])
    return record


def build(args):
    primary = primary_commitments(args.series, args.verification)
    base = asset_map(ROOT)
    require(len(base) == 19, "The reviewed v2 inventory must contain 18 Python files plus requirements")
    engine, guard = guard_commitment(base, args.guard_manifest)
    overlay, compatibility = compatibility_commitment(base, args.compatibility_manifest)
    official, requirements = requirements_commitment(base)
    expected = baked_assets(base, engine, primary["selected_variant"], overlay, official)
    source, build_path, patch_path = [local(name) for name in (args.source_dir, args.output, args.patch)]
    require(source.parent == ROOT / "benchmarks" and source != ROOT / primary["benchmark_source_snapshot"],
            "The release snapshot must be a new directory directly below benchmarks")
    require(not source.exists() and not build_path.exists() and not patch_path.exists(),
            "Release build/source/patch already exists; immutable builds cannot be overwritten")
    for name, content in expected.items():
        if name.endswith(".py"):
            ast.parse(content.decode(), filename=name)
    source.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="release-source-", dir=source.parent) as temporary:
        staging = Path(temporary) / "source"
        for name, content in expected.items():
            destination = staging / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(content)
        probe = interface_probe(staging, primary["selected_variant"])
        release_hash = source_hash(staging)
        require(release_hash != primary["benchmark_source_sha256"], "Release source must have its own SHA")
        exact_snapshot(staging, expected)
        require(primary_commitments(args.series, args.verification) == primary,
                "Primary source/selection changed during the build")
        staging.rename(source)
    patch_path.parent.mkdir(parents=True, exist_ok=True)
    with patch_path.open("x", encoding="utf-8") as stream:
        stream.write(source_patch(base, expected))
    record = {
        "schema_version": 1, "created_utc": utc_now(), "status": "release_source_frozen",
        "release_id": "v3", "series": args.series, "primary": primary,
        "benchmark_source_sha256": primary["benchmark_source_sha256"],
        "release_source_sha256": release_hash, "release_source": relative(source),
        "actual_code_path": relative(source / "solution.py"),
        "selected_tag": primary["selected_tag"], "selected_variant": primary["selected_variant"],
        "selection_stage": primary["selection_stage"], "independent_test": False,
        "historical_v2_metrics_reassigned_to_release": False, "guard": guard, "compatibility": compatibility,
        "requirements": requirements,
        "defaults": intended_defaults(primary["selected_variant"]),
        "research_infrastructure_overrides": INFRA_OVERRIDES, "research_provider": RESEARCH_PROVIDER,
        "patch_path": relative(patch_path), "patch_sha256": digest(patch_path),
        "builder_path": relative(Path(__file__)), "builder_sha256": digest(Path(__file__)),
        "requirements_in_core_source_hash": False,
        "source_assets": [{"path": name, "base_sha256": hashlib.sha256(base[name]).hexdigest() if name in base else None,
                           "release_sha256": hashlib.sha256(content).hexdigest(),
                           "bytes": len(content), "changed": base.get(name) != content}
                          for name, content in sorted(expected.items())],
        "baseline_interface_check": probe,
        "checks": {"primary_v2_verifier_passed": True, "primary_v2_source_unchanged": True,
                   "guard_scope_and_tests": True, "platform_compatibility_overlay_and_tests": True,
                   "exact_source_diff": True,
                   "requirements_exact_official": True, "separate_release_sha": True,
                   "bare_baseline_interface": True, "selected_defaults_and_api_limits": True},
    }
    atomic_json(build_path, record, exclusive=True)
    verify_build(build_path)
    print(json.dumps({"status": record["status"], "build": relative(build_path),
                      "release_source": relative(source), "actual_code_path": record["actual_code_path"],
                      "benchmark_source_sha256": record["benchmark_source_sha256"],
                      "release_source_sha256": release_hash, "selected_variant": record["selected_variant"],
                      "api_calls": 0, "training_runs": 0}, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", default=DEFAULT_SERIES)
    parser.add_argument("--guard-manifest", default=GUARD_NAME + "/manifest.json")
    parser.add_argument("--compatibility-manifest", default=COMPATIBILITY_NAME + "/manifest.json")
    parser.add_argument("--verification", default="validation/llm_results_verification.json")
    parser.add_argument("--source-dir", default=SOURCE_NAME)
    parser.add_argument("--output", default=BUILD_NAME)
    parser.add_argument("--patch", default=PATCH_NAME)
    parser.add_argument("--check", action="store_true", help="Validate an existing build, without API/fitting/scoring")
    args = parser.parse_args()
    try:
        if args.check:
            record = verify_build(args.output, live_interface=True)
            print(json.dumps({"status": "passed", "benchmark_source_sha256": record["benchmark_source_sha256"],
                              "release_source_sha256": record["release_source_sha256"],
                              "api_calls": 0, "training_runs": 0}, indent=2))
            return 0
        return build(args)
    except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        print("Release build failed: " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
