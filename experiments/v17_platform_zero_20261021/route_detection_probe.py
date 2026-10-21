"""Exact-archive parser probes only: no fits, API, predictions or outer labels."""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[2]
CASES = {
    "classification_negated_anomaly": "Task type: classification. Predict the supplied binary target.\n\nPrimary metric: ROC AUC.\n\nDo not perform anomaly detection; this is supervised learning.",
    "classification_background_outlier": "Task type: classification. Predict the supplied binary target.\n\nPrimary metric: ROC AUC.\n\nBackground: outlier detection was used during an earlier data-cleaning project.",
    "regression_negated_anomaly": "Task type: regression. Predict the continuous target.\n\nPrimary metric: RMSE.\n\nDo not perform anomaly detection.",
    "classification_ru_negated_clustering": "Task type: classification. Predict the supplied target.\n\nPrimary metric: Macro F1.\n\nЭто не задача кластеризации, нужны известные метки классов.",
    "classification_secondary_ranking": "Task type: classification. Predict the supplied target.\n\nPrimary metric: Macro F1.\n\nAdditional diagnostic for a separate experiment: NDCG@10.",
    "classification_text": "Task type: classification. Predict the supplied binary target using numeric features and a text column.\n\nPrimary metric: ROC AUC.",
    "positive_anomaly_control": "Task type: unsupervised anomaly detection.\n\nPrimary metric: ROC AUC.",
    "positive_clustering_control": "Task type: clustering.\n\nPrimary metric: Silhouette.\n\nNumber of clusters: 3.",
    "positive_ranking_control": "Task type: ranking.\n\nPrimary metric: NDCG@10.",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def worker(version):
    # Keep ambient task overrides from contaminating the archive comparison.
    for key in tuple(os.environ):
        if key.startswith("FRANKEN_"):
            os.environ.pop(key)
    archive = ROOT / "submissions" / f"frankenml_solution_{version}_flat.zip"
    result = {"version": version, "archive_sha256": sha(archive), "parser": {}, "synthetic_loads": {}}
    with tempfile.TemporaryDirectory(prefix="frankenml_route_source_") as temp:
        folder = Path(temp)
        with zipfile.ZipFile(archive) as zipped:
            for name in zipped.namelist():
                if Path(name).name != name:
                    raise ValueError("Only flat audited archives are supported")
                (folder / name).write_bytes(zipped.read(name))
            source = zipped.read("frankenml_data.py").decode()
        result["data_source_sha256"] = hashlib.sha256(source.encode()).hexdigest()
        result["route_source"] = next(({
            "line": node.lineno,
            "sha256": hashlib.sha256(ast.get_source_segment(source, node).encode()).hexdigest(),
            "source": ast.get_source_segment(source, node),
        } for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == "_task_kind"), None)
        sys.path.insert(0, str(folder))
        import frankenml_data as data
        import pandas as pd
        from frankenml_metrics import CLASSIFICATION_METRICS

        descriptions = {**CASES, **{
            f"official_{kind}": (ROOT / "official" / f"{kind}_task.md").read_text(encoding="utf-8-sig")
            for kind in ("classification", "regression")}}
        for name, description in descriptions.items():
            outcome = {"description_sha256": hashlib.sha256(description.encode()).hexdigest()}
            if not name.startswith("official_"):
                outcome["description"] = description
            try:
                metric = data._infer_metric(description)
                outcome["metric"] = metric
                outcome["task_type"] = (data._task_kind(description, metric) if hasattr(data, "_task_kind")
                                        else "classification" if metric in CLASSIFICATION_METRICS else "regression")
                outcome["status"] = "ok"
            except Exception as exc:
                outcome.update(status="error", exception_type=type(exc).__name__, error=str(exc))
            result["parser"][name] = outcome

        for name in ("classification_text", "classification_negated_anomaly", "classification_background_outlier"):
            with tempfile.TemporaryDirectory(prefix="frankenml_route_task_") as task_temp:
                path = Path(task_temp)
                text = "A descriptive synthetic note with several words about an ordinary product record. "
                train = pd.DataFrame({"id": [f"r{i:03d}" for i in range(40)], "amount": [i / 10 for i in range(40)],
                                      "comment": [text + str(i) for i in range(40)], "label": [i % 2 for i in range(40)]})
                test = pd.DataFrame({"id": ["test_a", "test_b"], "amount": [1.2, 3.4], "comment": [text, text + "Extra."]})
                train.to_csv(path / "train.csv", index=False)
                test.to_csv(path / "test.csv", index=False)
                pd.DataFrame({"id": test.id, "label": [0., 0.]}).to_csv(path / "sample_submission.csv", index=False)
                pd.DataFrame([
                    {"column": "id", "dtype": "string", "role": "id"},
                    {"column": "amount", "dtype": "float", "role": "feature"},
                    {"column": "comment", "dtype": "text", "role": "feature"},
                    {"column": "label", "dtype": "category", "role": "target"},
                ]).to_csv(path / "data_dictionary.csv", index=False)
                description = descriptions[name] + "\n\nFiles: train.csv, test.csv, data_dictionary.csv, sample_submission.csv.\nOutput: submission.csv."
                (path / "task.md").write_text(description)
                try:
                    task = data.load_task(path / "task.md")
                    result["synthetic_loads"][name] = {
                        "status": "ok", "task_type": task.task_type, "metric": task.metric,
                        "target": task.target, "training_labels_retained": task.y is not None,
                        "classes": task.classes, "output_kind": task.output_kind,
                        "features": list(task.X.columns), "text_columns": task.profile.get("text_columns", []),
                    }
                except Exception as exc:
                    result["synthetic_loads"][name] = {"status": "error", "exception_type": type(exc).__name__, "error": str(exc)}
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        worker(sys.argv[2])
    else:
        output = Path(__file__).with_name("route_detection_audit.json")
        if output.exists():
            raise SystemExit("Refusing to overwrite existing evidence")
        versions = {}
        for version in ("v7", "v17"):
            completed = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", version],
                                       check=True, capture_output=True, text=True)
            versions[version] = json.loads(completed.stdout)
        result = {"scope": "exact archived parsers and synthetic labeled input files only",
                  "models_fitted": False, "api_calls": False, "outer_labels_read": False,
                  "production_modified": False, "script_sha256": sha(Path(__file__)), "versions": versions,
                  "official_document_sha256": {kind: sha(ROOT / "official" / f"{kind}_task.md")
                                               for kind in ("classification", "regression")}}
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({"output": str(output), "sha256": sha(output),
                          "parser_cases_per_version": len(CASES) + 2,
                          "synthetic_loads_per_version": 3}))
