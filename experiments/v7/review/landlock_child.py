"""Apply real Landlock only in this disposable process; no model fitting/API."""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import platform
import sys
import traceback


def main():
    root, work = (Path(x).resolve() for x in sys.argv[1:])
    sys.dont_write_bytecode = True
    import frankenml_sandbox
    abi, reason = frankenml_sandbox._landlock_abi()
    result = {"status": "started", "kernel": platform.release(), "abi": abi,
              "only_subprocess_isolated": True, "external_api_calls": 0, "models_fitted": 0,
              "checks": {}, "preloaded_local_modules": sorted(x for x in sys.modules if x.startswith("frankenml_"))}
    if abi < 3:
        result.update(status="unavailable", reason=reason)
        print(json.dumps(result))
        return
    try:
        result["installed_abi"] = frankenml_sandbox._install_landlock(work, root)
    except Exception as exc:
        result.update(status="unavailable", reason=f"{type(exc).__name__}: {exc}")
        print(json.dumps(result))
        return
    checks = result["checks"]
    try:
        checks["only_sandbox_preloaded"] = result["preloaded_local_modules"] == ["frankenml_sandbox"]
        importlib.invalidate_caches()
        sys.path_importer_cache.pop(str(root), None)
        checks["root_directory_listing_allowed"] = "frankenml_models.py" in os.listdir(root)
        imported = {}
        for name in ("frankenml_models", "frankenml_supervised_features", "frankenml_llm_vocabulary",
                     "frankenml_worker", "frankenml_engine"):
            module = importlib.import_module(name)
            imported[name] = str(Path(module.__file__).resolve())
        result["cold_imported_modules"] = imported
        checks["cold_imports_resolve_to_copied_root"] = all(Path(path).parent == root for path in imported.values())
        checks["source_file_read_allowed"] = bool((root / "frankenml_models.py").read_bytes())
        try:
            (root / "marker.txt").read_bytes()
        except PermissionError:
            checks["neighbor_marker_read_denied"] = True
        else:
            checks["neighbor_marker_read_denied"] = False
        try:
            fd = os.open(root / "frankenml_models.py", os.O_WRONLY | os.O_APPEND)
        except PermissionError:
            checks["source_write_open_denied"] = True
        else:
            os.close(fd)
            checks["source_write_open_denied"] = False
        try:
            fd = os.open(root / "new_outside_work.txt", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except PermissionError:
            checks["create_outside_work_denied"] = True
        else:
            os.close(fd)
            checks["create_outside_work_denied"] = False
        (work / "allowed_probe.txt").write_text("ok")
        checks["work_directory_write_read_allowed"] = (work / "allowed_probe.txt").read_text() == "ok"
        result["status"] = "passed" if all(checks.values()) else "failed"
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    print(json.dumps(result))
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
