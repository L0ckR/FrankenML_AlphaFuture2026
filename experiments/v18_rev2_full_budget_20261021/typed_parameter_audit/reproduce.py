#!/usr/bin/env python3
"""Read exact release normalizers; validate constructors only, never fit.

No CSV, NPZ, predictions, evaluator, API configuration or raw LLM text is read.
Only three explicitly selected AST definitions from each release are executed.
This is an audit sidecar, not a modification of any frozen release or runner.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
from pathlib import Path
from typing import Any
import zipfile

import numpy as np
import sklearn
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor,
                              HistGradientBoostingClassifier, HistGradientBoostingRegressor)
from sklearn.ensemble._forest import _get_n_samples_bootstrap

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
VERSIONS = ("v7", "v17", "v18_rev2")
EXPECTED = {
    "v7": "fcd4f214025559640117dbdf200c1ee5fd11aca23e7ab1358e810931d2193a35",
    "v17": "969dc9d68767cdb3f7f5eda2a69f431b7facfd7aaf1fce8adea7e501b0e66210",
    "v18_rev2": "f4ea8858db0d60a94fe17d69005a64328882e32e59aaac82223dca319822d2a7",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def typed(value):
    return {"value": value, "type": type(value).__name__}


def forbidden_fit(*args, **kwargs):
    raise AssertionError("Model fitting is forbidden in this audit")


CLASSES = {
    "HistGradientBoostingClassifier": HistGradientBoostingClassifier,
    "HistGradientBoostingRegressor": HistGradientBoostingRegressor,
    "ExtraTreesClassifier": ExtraTreesClassifier,
    "ExtraTreesRegressor": ExtraTreesRegressor,
}
for cls in CLASSES.values():
    cls.fit = forbidden_fit


def validate(cls, params):
    try:
        cls(**params)._validate_params()
        return {"passed": True}
    except Exception as exc:
        return {"passed": False, "exception": type(exc).__name__, "message": str(exc)}


def load_normalizer(archive):
    with zipfile.ZipFile(archive) as zipped:
        raw = zipped.read("frankenml_models.py")
        source = raw.decode()
        tree = ast.parse(source)
        picked, functions = [], {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_ALLOWED" for t in node.targets):
                picked.append(node)
            if isinstance(node, ast.FunctionDef) and node.name in {"_bounded_number", "_clean_parameters"}:
                picked.append(node)
                functions[node.name] = {"line": node.lineno, "end_line": node.end_lineno,
                    "source_sha256": sha(ast.get_source_segment(source, node).encode())}
        assert len(picked) == 3
        namespace = {"np": np, "Any": Any}
        exec(compile(ast.Module(body=picked, type_ignores=[]), str(archive) + ":normalizers_only", "exec"), namespace)
        clean_node = next(n for n in picked if isinstance(n, ast.FunctionDef) and n.name == "_clean_parameters")
        bounds = next(ast.literal_eval(n.value) for n in clean_node.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == "float_bounds" for t in n.targets))
        hashes = {"frankenml_models.py": sha(raw)}
        identity_functions = {}
        if "frankenml_candidates.py" in zipped.namelist():
            raw_identity = zipped.read("frankenml_candidates.py")
            identity_source = raw_identity.decode()
            hashes["frankenml_candidates.py"] = sha(raw_identity)
            for node in ast.parse(identity_source).body:
                if isinstance(node, ast.FunctionDef) and node.name in {"_number", "effective_config", "semantic_fingerprint"}:
                    identity_functions[node.name] = {"line": node.lineno, "end_line": node.end_lineno,
                        "source_sha256": sha(ast.get_source_segment(identity_source, node).encode())}
        branches = {}
        for node in ast.walk(clean_node):
            if not isinstance(node, ast.If):
                continue
            test = ast.unparse(node.test)
            if test in {"key == 'max_features'", "key == 'max_samples'", "key in {'min_samples_leaf', 'min_samples_split'}"}:
                branches[test] = {"line": node.lineno,
                    "body_ast_sha256": sha(ast.dump(ast.Module(body=node.body, type_ignores=[]), include_attributes=False).encode())}
        return namespace, bounds, {"member_sha256": hashes, "normalizer_functions": functions,
                                   "identity_functions": identity_functions, "union_parameter_branches": branches}


def main():
    records = []
    cases = [
        (name, "histgb", "max_features", value, {})
        for name in ("HistGradientBoostingClassifier", "HistGradientBoostingRegressor")
        for value in (1.0, .85)
    ] + [
        (name, "extra_trees", key, value, extra)
        for name in ("ExtraTreesClassifier", "ExtraTreesRegressor")
        for key, value, extra in (
            ("max_features", 1.0, {}), ("max_features", 1, {}),
            ("max_samples", 1.0, {"bootstrap": True}),
            ("max_samples", 1, {"bootstrap": True}),
            ("max_samples", .5, {"bootstrap": True}),
            ("min_samples_leaf", 1.0, {}), ("min_samples_split", 1.0, {}))
    ]
    for version in VERSIONS:
        archive = ROOT / "submissions" / f"frankenml_solution_{version}_flat.zip"
        archive_sha = sha(archive.read_bytes())
        assert archive_sha == EXPECTED[version]
        namespace, bounds, provenance = load_normalizer(archive)
        clean = namespace["_clean_parameters"]
        observations = []
        for class_name, family, key, value, extra in cases:
            params = {**extra, key: value}
            normalized, ignored = clean(family, params)
            row = {"estimator": class_name, "family": family, "parameter": key,
                   "requested": typed(value), "normalized": typed(normalized[key]),
                   "requested_validation": validate(CLASSES[class_name], params),
                   "normalized_validation": validate(CLASSES[class_name], normalized),
                   "ignored": ignored}
            if family == "extra_trees" and key == "max_samples":
                row["bootstrap_sample_count_for_100_rows_without_fit"] = {
                    "requested": _get_n_samples_bootstrap(100, value),
                    "normalized": _get_n_samples_bootstrap(100, normalized[key])}
            observations.append(row)
        boundary_drift = []
        for family, allowed in namespace["_ALLOWED"].items():
            for key, (lower, upper) in sorted(bounds.items()):
                if key not in allowed:
                    continue
                for name, value in (("lower", lower), ("upper", upper)):
                    requested = float(value)
                    normalized = clean(family, {key: requested})[0][key]
                    if type(normalized) is not float:
                        boundary_drift.append({"family": family, "parameter": key, "boundary": name,
                                               "requested": typed(requested), "normalized": typed(normalized)})
        records.append({"version": version, "archive": str(archive), "archive_sha256": archive_sha,
                        **provenance, "constructor_only_probes": observations,
                        "float_bounds_type_drift": boundary_drift})
    work_parent = ROOT / "experiments/v18_rev2_full_budget_20261021/runs/adaptive/original_classification_shift/task/frankenml_runs"
    work = next(work_parent.glob("*"))
    trial = work / "trials/t013_71ac06fd"
    request = json.loads((trial / "request.json").read_text())
    evidence = json.loads((trial / "evidence.json").read_text())
    result = {"scope": "Constructor validation and normalization only; no fits, API, CSV, NPZ, prediction or outer-label reads.",
        "models_fitted": False, "api_calls": 0, "outer_labels_read": False,
        "script_sha256": sha(Path(__file__).read_bytes()),
        "versions": {"numpy": np.__version__, "sklearn": sklearn.__version__},
        "bootstrap_helper": {"source_path": inspect.getsourcefile(_get_n_samples_bootstrap),
            "source_sha256": sha(inspect.getsource(_get_n_samples_bootstrap).encode()),
            "purpose": "Exact sklearn bootstrap-count interpretation without fitting or data arrays"},
        "observed_failed_trial": {"trial_id": "t013_71ac06fd",
            "artifact_sha256": {name: sha((trial / name).read_bytes()) for name in
                ("candidate.json", "request.json", "execution.json", "evidence.json")},
            "requested_max_features": typed(request["candidate"]["params"]["max_features"]),
            "recorded_effective_max_features": typed(evidence["effective_config"]["params"]["max_features"]),
            "status": evidence.get("status"), "training_completed": evidence.get("training_completed")},
        "release_probes": records,
        "causal_limit": "Observed local trial failure; the same boundary defect is already in v7. This does not establish a cause of the historical Boosters zero."}
    destination = OUT / "evidence.json"
    with destination.open("x") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"evidence": str(destination), "models_fitted": False,
        "probes": sum(len(r["constructor_only_probes"]) for r in records),
        "requested_valid_but_normalized_invalid": sum(
            p["requested_validation"]["passed"] and not p["normalized_validation"]["passed"]
            for r in records for p in r["constructor_only_probes"])}))


if __name__ == "__main__":
    main()
