"""Reproducible runtime fix for the measured v19 rev1 release. Models and search are unchanged."""
from __future__ import annotations
import ast
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE_SHA256 = "6cd14f55c8beaaadb21b7d63b8657c09152f953aa6e9c2d8e4fb03cee45385a4"


def build(source: Path, output: Path):
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Expected the original immutable v19 rev1 archive")
    with zipfile.ZipFile(source) as archive:
        original = {name: archive.read(name) for name in archive.namelist()}
    files = dict(original)

    def replace(name, before, after, count=1):
        text = files[name].decode()
        if text.count(before) != count:
            raise ValueError(f"Unexpected v19 rev1 source at {name}: {before[:50]}")
        files[name] = text.replace(before, after).encode()

    for name in ("frankenml_worker.py", "frankenml_domain.py", "frankenml_special_models.py"):
        replace(name, "from threadpoolctl import threadpool_limits",
                "from frankenml_threads import safe_threadpool_limits as threadpool_limits")
    replace("frankenml_models.py", "from contextlib import nullcontext\n", "")
    replace("frankenml_models.py", "    try:\n        from threadpoolctl import threadpool_limits\n"
            "        thread_context = threadpool_limits(limits=threads)\n    except ImportError:\n"
            "        thread_context = nullcontext()\n",
            "    from frankenml_threads import safe_threadpool_limits\n"
            "    thread_context = safe_threadpool_limits(limits=threads)\n")
    replace("frankenml_worker.py", '    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):\n'
            '        os.environ[name] = str(threads)\n',
            '    from frankenml_threads import configure_thread_environment, thread_control_diagnostics\n'
            '    configure_thread_environment(threads)\n')
    replace("frankenml_worker.py", '    report["isolation"] = isolation\n',
            '    report["isolation"] = isolation\n    report["thread_control"] = thread_control_diagnostics()\n')
    replace("solution.py", '    try:\n        allowed = sorted(os.sched_getaffinity(0))\n'
            '        os.sched_setaffinity(0, set(allowed[:conf.threads]))\n'
            '    except (AttributeError, OSError):\n        pass\n',
            '    from frankenml_threads import configure_thread_environment, restrict_cpu_affinity, available_affinity\n'
            '    affinity_control = restrict_cpu_affinity(conf.threads)\n')
    replace("solution.py", '    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):\n'
            '        env[key] = str(conf.threads)\n', '    configure_thread_environment(conf.threads, env)\n')
    replace("solution.py", '"affinity_cpus": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None}',
            '"affinity_cpus": available_affinity(), "affinity_control": affinity_control}')
    replace("frankenml_config.py", "memory_mb: int = 26000", "memory_mb: int = 32768")
    replace("frankenml_config.py", 'env_int("FRANKEN_MEMORY_MB", 26000, 512, 28000)',
            'env_int("FRANKEN_MEMORY_MB", 32768, 512, 32768)')
    replace("frankenml_config.py", "int(actual * .82)", "int(actual - min(1024, actual * .05))")
    helper_archive = ROOT / "submissions/frankenml_solution_v21_rev1_experimental_flat.zip"
    if hashlib.sha256(helper_archive.read_bytes()).hexdigest() != "b7928c6cb0f0a932176ef73a97a6fa685876be9fe2824df7f2102d9ec25f5a10":
        raise ValueError("Thread control helper archive differs from the reviewed source")
    with zipfile.ZipFile(helper_archive) as helper:
        files["frankenml_threads.py"] = helper.read("frankenml_threads.py")
    for name, data in files.items():
        if "/" in name or "\\" in name:
            raise ValueError("Flat archives only")
        if name.endswith(".py"):
            ast.parse(data, filename=name)
    if files["requirements.txt"] != (ROOT / "requirements.txt").read_bytes():
        raise ValueError("Requirements mismatch")
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 10, 22, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
    return {"source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "output": str(output), "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "files": len(files), "changed_existing_files": sorted(name for name in original if files[name] != original[name]),
            "added_files": sorted(set(files) - set(original)), "requirements_unchanged": True}


if __name__ == "__main__":
    print(json.dumps(build(ROOT / "submissions/frankenml_solution_v19_rev1_flat.zip",
                           ROOT / "submissions/frankenml_solution_v19_rev1_runtimefix_flat.zip"), indent=2))
