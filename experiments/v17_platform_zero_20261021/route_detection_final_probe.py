"""Extend the preserved initial probe to rev3 and six frozen task descriptions."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import route_detection_probe as base


MANIFEST = base.ROOT / "experiments/v18_rev3_full_budget_20261022/input_manifest.json"


def frozen_documents():
    # Only manifest metadata and task Markdown are opened; never input arrays.
    documents = {}
    for case in json.loads(MANIFEST.read_text())["cases"]:
        metadata = case["metadata"]
        path = Path(case["case_directory"]) / "task.md"
        actual = base.sha(path)
        if actual != metadata["task_sha256"]:
            raise ValueError("Frozen task description hash mismatch")
        documents[metadata["name"]] = {
            "path": str(path), "sha256": actual, "description": path.read_text(),
            "expected_task_type": metadata["task_type"], "expected_metric": metadata["metric"],
        }
    return documents


if __name__ == "__main__":
    documents = frozen_documents()
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        # The initial loader fixture lacked explicit positive/probability output
        # declarations. Preserve that evidence, and make this fixture complete.
        for key in ("classification_text", "classification_negated_anomaly", "classification_background_outlier"):
            base.CASES[key] += "\n\nPredict the probability of the positive class in the label column.\nPositive class: 1\n"
        base.CASES.update({"frozen_" + name: value["description"] for name, value in documents.items()})
        base.worker(sys.argv[2])
    else:
        output = Path(__file__).with_name("route_detection_verified_audit.json")
        if output.exists():
            raise SystemExit("Refusing to overwrite existing evidence")
        versions = {}
        for version in ("v7", "v17", "v18_rev3"):
            completed = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", version],
                                       check=True, capture_output=True, text=True)
            versions[version] = json.loads(completed.stdout)
        result = {
            "scope": "exact archived parsers, official/frozen Markdown and synthetic labeled loader fixtures only",
            "models_fitted": False, "api_calls": False, "outer_labels_read": False,
            "real_data_arrays_opened": False, "production_modified": False,
            "script_sha256": base.sha(Path(__file__)), "base_script_sha256": base.sha(Path(base.__file__)),
            "manifest_sha256": base.sha(MANIFEST),
            "frozen_documents": {name: {k: v for k, v in value.items() if k != "description"}
                                 for name, value in documents.items()},
            "official_document_sha256": {kind: base.sha(base.ROOT / "official" / f"{kind}_task.md")
                                         for kind in ("classification", "regression")},
            "versions": versions,
        }
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({"output": str(output), "sha256": base.sha(output),
                          "parser_cases_per_version": len(base.CASES) + 2 + len(documents),
                          "synthetic_loads_per_version": 3}))
