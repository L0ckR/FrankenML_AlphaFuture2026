"""Nofit audit: frozen constructor matrices and a prospective screening module.

Only supplied agent input matrices are deserialized. Evaluator NPZ files and
model/prediction artifacts are never opened; no metric is computed.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import pickle
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_v21_comparison_inputs import sha, bundle_signature, _no_network


def audit(manifest_path, source, module_path, output):
    import numpy as np
    sys.addaudithook(_no_network)
    manifest_path, source, module_path, output = map(Path, (manifest_path, source, module_path, output))
    manifest = json.loads(manifest_path.read_text())
    sys.path.insert(0, str(source))
    spec = importlib.util.spec_from_file_location("prospective_screening", module_path)
    screening = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(screening)
    result = {"schema_version": 1, "manifest_sha256": sha(manifest_path),
        "screening_module_sha256": sha(module_path), "audit_script_sha256": sha(__file__),
        "models_fitted": 0, "provider_calls": 0, "quality_metrics_computed": False,
        "outer_arrays_opened": False, "cases": {},
        "scope": "Prospective plan availability and index contracts; not quality evidence"}
    for name, item in manifest["cases"].items():
        contract_path = Path(item["input_contract"]["path"])
        assert sha(contract_path) == item["input_contract"]["sha256"]
        contract = json.loads(contract_path.read_text())
        for file, digest in contract["source_file_sha256"].items():
            assert sha(source / file) == digest
        split_path = Path(item["common_split"]["path"])
        assert sha(split_path) == item["common_split"]["sha256"] == contract["split_sha256"]
        report_path = Path(item["preparation_report"]["path"])
        assert sha(report_path) == item["preparation_report"]["sha256"]
        report = json.loads(report_path.read_text())
        split = json.loads(split_path.read_text())
        matrix = contract["matrix_bundle"]
        assert sha(matrix["path"]) == matrix["sha256"]
        with Path(matrix["path"]).open("rb") as stream:
            inputs = pickle.load(stream)
        assert bundle_signature(inputs) == contract["matrix_signature"]
        X, groups = inputs["X"], inputs["groups"]
        train, valid, confirmation = (np.asarray(split[k], dtype=np.int64)
            for k in ("train_indices", "valid_indices", "confirmation_indices"))
        task_type = inputs["metadata"]["task_type"]
        n_classes = len(inputs["classes"] or [])
        y_train = inputs["y"][train] if task_type == "classification" else None
        args = dict(task_type=task_type, y_train=y_train, groups=groups,
                    n_classes=n_classes, seed=manifest["seed"])
        rungs, metadata = screening.make_screening_plan(X, train, valid, report["split_info"], **args)
        repeat, again = screening.make_screening_plan(X, train, valid, report["split_info"], **args)
        assert metadata == again
        components, _ = screening._components(X, groups)
        checks = []
        previous = set()
        for rung, repeated in zip(rungs, repeat):
            selected = set(map(int, rung["train_idx"]))
            selected_units = set(components[rung["train_idx"]])
            whole = all((int(pos) in selected) == (int(components[pos]) in selected_units) for pos in train)
            row = {"rung_id": rung["rung_id"], "train_rows": rung["train_rows"],
                "train_indices_sha256": rung["train_indices_sha256"],
                "valid_indices_sha256": rung["valid_indices_sha256"],
                "strict_primary_subset": selected <= set(train),
                "validation_order_unchanged": np.array_equal(rung["valid_idx"], valid),
                "confirmation_disjoint": not bool(selected & set(confirmation)),
                "whole_primary_components": whole, "nested": previous <= selected,
                "deterministic": np.array_equal(rung["train_idx"], repeated["train_idx"]),
                "all_declared_classes_present": (True if y_train is None else
                    len(set(inputs["y"][rung["train_idx"]])) == n_classes),
                "full_fidelity": rung["full_fidelity"]}
            assert all(row[k] for k in ("strict_primary_subset", "validation_order_unchanged",
                "confirmation_disjoint", "whole_primary_components", "nested", "deterministic",
                "all_declared_classes_present"))
            previous = selected
            checks.append(row)
        result["cases"][name] = {"source_archive_sha256": contract["source_archive_sha256"],
            "input_contract_sha256": sha(contract_path), "split_sha256": sha(split_path),
            "engine_split_hash": contract["engine_split_hash"],
            "split_kind": report["split_info"]["kind"], "plan": metadata, "rung_checks": checks}
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False, default=lambda x: bool(x) if isinstance(x, np.bool_) else x)
        stream.write("\n")
    print(json.dumps({k: {"available":v["plan"]["available"], "reason":v["plan"]["reason"],
        "rows":[r["train_rows"] for r in v["rung_checks"]]} for k,v in result["cases"].items()}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--module", type=Path, default=ROOT / "src/frankenml_screening.py")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    audit(a.manifest, a.source, a.module, a.output)
