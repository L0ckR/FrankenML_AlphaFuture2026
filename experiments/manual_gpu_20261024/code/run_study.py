#!/usr/bin/env python3
"""Independent GPU manual research; outer evaluation waits for the live study.

The workers are human-designed references, not live-LLM attempts.  No outcome is
read while freezing or waiting.  Historical evaluators and experiments remain
unchanged.  A failed attempt is terminal and is never silently retried.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PRIOR_RUNNER = ROOT / "scripts/run_v30_comparison.py"
PRIOR_RUNNER_SHA = "bb6253e38c758228643d81733309157f2f8ee91f36eb6426d7638e9b8538c703"
PRIOR_PLAN = ROOT / "experiments/v30_rev1_hourly_20261024/comparison_hourly/comparison_plan.json"
PRIOR_PLAN_SHA = "fac22f3420246563abe010152ada4a6acaf04ba409c9d72ba03e6bf542f14dc8"
CASES = ("original_regression", "original_classification_shift")
SETTINGS = {"seconds": 3600, "threads": 1, "memory_mb": 24576, "seed": 20261028}
PURPOSE = "independent_gpu_manual_wids_and_multiclass_research_resource_unmatched_to_live_agents"
SUPERSEDED_CPU_PLAN = ROOT / "experiments/manual_deep_20261024/study_plan.json"
SUPERSEDED_CPU_PLAN_SHA = "3dd8aa321a02c452961276616ca752b61a38b382c91c2a33c4c6983e2fce5c43"
GPU_UUID = "GPU-41cc80f9-5a22-0e8a-70d1-e19d9e2a8dff"
GPU_RUNTIME = Path("/home/lockr/.cache/frankenml_manual_gpu_runtime_20261024")
PUBLICATION_GRACE_SECONDS = 15
MIN_HOST_AVAILABLE_MIB = 8192
LIMITATIONS = [
    "Two previously exposed development tasks, one split and seed; these results are not independent holdout evidence, SOTA or Boosters points.",
    "Human-designed GPU search gets a 3600-second ceiling per task, one NVIDIA RTX 4070 Ti SUPER GPU, one logical CPU (15), one thread and 24576 MiB sampled aggregate RSS. This is NOT an equal-compute comparison with the eight-CPU live agents. Search, preprocessing, confirmation and full refit share the hour; actual time is reported.",
    "The exact V30 primary fit/validation/confirmation row arrays are reused. V22/V28 retain their originally recorded inner policies, so equal outer rows do not imply identical historical inner selection policies.",
    "Regression has no independent confirmation reserve and preserves the temporal split. Adaptive development scores and earlier temporal checks must not be described as independent confirmation.",
    "Classification confirmation is used once after the development decision is locked; it is not a new hyperparameter or ensemble-weight selection set.",
    "Manual methods are not LLM-generated and are not qualified_live_llm. Historical agent failures remain failures and no controls are retrained. GPU reference work may overlap the live agents on the same host; CPU15 affinity, one thread and nice19 reduce but do not eliminate shared-host interference.",
    "The two GPU research tasks run sequentially on one GPU. A separate cloned research runtime replaces CPU PyTorch with PyTorch2.5.1+cu124 and records its complete package/file inventory. The old CPU runtime, agents and source releases remain unchanged. This runtime difference further prevents an equal-compute or isolated-tool claim. Backend/device execution is recorded per fit; installations occur only before freeze, never inside a fit.",
    "No per-dataset production routing or release winner is selected here. Improvements require general tools and further independent validation before a generalization claim.",
    "The supervisor samples aggregate RSS, records actual wall time and allows 15 seconds for final publication beyond the training ceiling. It also terminates only its own current research attempt if host available RAM drops below 8192 MiB. These are sampled protections, not a writable kernel memory/CPU cgroup or a guarantee of zero contention.",
]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def safe_error(exc):
    text = type(exc).__name__ + ": " + str(exc)
    for key, value in os.environ.items():
        if value and any(word in key.upper() for word in ("TOKEN", "SECRET", "PASSWORD", "API_KEY")):
            text = text.replace(value, "[REDACTED]")
    text = re.sub(r"(?:oc_sk_|sk-)[A-Za-z0-9_\-]{8,}", "[REDACTED]", text)
    return text[:1800]


def prior_module():
    require(sha(PRIOR_RUNNER) == PRIOR_RUNNER_SHA, "Frozen V30 runner changed")
    spec = importlib.util.spec_from_file_location("_manual_deep_frozen_v30", PRIOR_RUNNER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _old_runtime_call(protocol, *, mode, full_runtime=False):
    """Use the original interpreter for helpers that enforce its sys.prefix.

    No frozen module/global is patched. Historical reads have another complete
    old+new receipt barrier inside the subprocess, not only in the caller.
    """
    require(mode in {"verify", "historical"}, "Unknown old-runtime read operation")
    prior = read(PRIOR_PLAN)
    executable = Path(prior["runtime_seal"]["base_venv"]) / "bin/python"
    require(sha(executable) == prior["python_binary_sha256"], "Old interpreter binary changed")
    script = """import importlib.util,json,sys
from pathlib import Path
source,expected,protocol,mode,full=sys.argv[1:]
spec=importlib.util.spec_from_file_location('_gpu_readonly_reader',source)
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
runner.require(runner.sha(source)==expected,'GPU reader source changed')
modern=runner.prior_module()
if mode=='verify':
    runner.require(runner.sha(protocol)==runner.PRIOR_PLAN_SHA,'Old protocol changed')
    prior,base=modern.verify(Path(protocol),full_runtime=full=='1')
    print(json.dumps({'verified':True,'plan_sha256':runner.sha(protocol)}))
else:
    plan=runner.read(protocol)
    prior,base=modern.verify(Path(plan['predecessor']['protocol']),full_runtime=full=='1')
    runner.require(runner.predecessor_ready(plan,modern,prior,base),'Old receipt/process barrier incomplete')
    runner.manual_completed(Path(protocol),plan)
    rows,binding=runner._historical_results_local(plan,modern,prior,base)
    print(json.dumps({'rows':rows,'binding':binding},allow_nan=False))
"""
    env = {key: value for key, value in os.environ.items()
           if key in {"PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "LD_LIBRARY_PATH"}}
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    result = subprocess.run([str(executable), "-c", script, str(Path(__file__).resolve()), sha(__file__),
        str(Path(protocol).resolve()), mode, "1" if full_runtime else "0"],
        env=env, cwd=ROOT, capture_output=True, text=True, timeout=240)
    require(result.returncode == 0, "Read-only old-runtime validation failed: "
            + safe_error(RuntimeError(result.stderr[-1500:])))
    value = json.loads(result.stdout)
    require(isinstance(value, dict), "Invalid old-runtime validation response")
    return value


def verify_prior(protocol, *, full_runtime=False):
    require(sha(protocol) == PRIOR_PLAN_SHA, "Exact old V30 protocol required")
    value = _old_runtime_call(protocol, mode="verify", full_runtime=full_runtime)
    require(value == {"verified": True, "plan_sha256": PRIOR_PLAN_SHA}, "Old verification identity differs")
    modern = prior_module()
    _, base = modern.legacy().helpers()
    return modern, read(protocol), base


def runtime_files(directory):
    return {str(path.relative_to(directory)): path for path in sorted(Path(directory).rglob("*"))
            if path.is_file() and "__pycache__" not in path.parts and path.suffix not in {".pyc", ".pyo"}}


def gpu_runtime_identity(path, base_runtime, *, full=False):
    import importlib.metadata
    path = Path(path).resolve()
    manifest = read(path)
    require(manifest.get("schema_version") == 1 and Path(manifest["base_venv"]).resolve() == GPU_RUNTIME.resolve()
            == Path(sys.prefix).resolve(), "Research must use the separate sealed GPU runtime interpreter")
    require(manifest["base_runtime"] == base_runtime, "GPU clone baseline binding differs")
    require(sha(base_runtime["path"]) == base_runtime["sha256"], "Old runtime seal changed")
    python = manifest["python"]
    require(Path(python["path"]).absolute() == GPU_RUNTIME / "bin/python"
            and Path(sys.executable).absolute() == GPU_RUNTIME / "bin/python"
            and python["sha256"] == sha(sys.executable), "GPU runtime Python binding differs")
    normalize = lambda value: re.sub(r"[-_.]+", "-", value).lower()
    packages = {normalize(distribution.metadata["Name"]): distribution.version
                for distribution in importlib.metadata.distributions()}
    expected_packages = {normalize(name): version for name, version in manifest["packages"].items()}
    require(packages == expected_packages, "GPU runtime installed distributions changed")
    require(expected_packages.get("torch") == "2.5.1+cu124", "Expected user-approved CUDA PyTorch2.5.1+cu124")
    require(manifest["torch"] == {"version": "2.5.1+cu124", "cuda": "12.4", "cuda_available": True},
            "CUDA Torch preflight identity differs")
    files = manifest["files"]
    require(isinstance(files, dict) and bool(files), "GPU runtime inventory is missing")
    for relative, digest in files.items():
        require(isinstance(relative, str) and not Path(relative).is_absolute() and ".." not in Path(relative).parts
                and isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest), "Unsafe runtime inventory entry")
    if full:
        actual = runtime_files(GPU_RUNTIME)
        require(set(actual) == set(files), "GPU runtime file inventory changed")
        require(all(sha(actual[name]) == digest for name, digest in files.items()), "GPU runtime sealed file changed")
        import torch
        require(str(torch.__version__) == manifest["torch"]["version"] and torch.version.cuda == "12.4"
                and torch.cuda.is_available(), "Sealed Torch GPU runtime is not operational")
    return {"base_venv": str(GPU_RUNTIME), "path": str(path), "sha256": sha(path)}


def design():
    return {
        "schema_version": 1, "purpose": PURPOSE, "settings": SETTINGS,
        "attempt_count": 2, "concurrency": 1,
        "cpu_pools": [[15], [15]], "cpu_nice": 19,
        "execution_device": "cuda", "cuda_visible_devices": "0",
        "minimum_host_available_memory_mib": MIN_HOST_AVAILABLE_MIB,
        "start_gate": "immediate_independent_user_authorized_no_predecessor_wait",
        "equal_compute_to_agents": False,
        "superseded_cpu_study": {"protocol": str(SUPERSEDED_CPU_PLAN), "plan_sha256": SUPERSEDED_CPU_PLAN_SHA,
                                 "runner_does_not_cancel_or_modify_old_queue": True},
        "case_order": list(CASES), "automatic_retry": False,
        "network_during_fits": False, "provider_calls": 0,
        "publication_grace_seconds": PUBLICATION_GRACE_SECONDS,
        "outer_read_barrier": {"prior_v29": 12, "prior_v30": 4, "manual": 2},
        "historical_control_arms": ["v22", "v28", "v30_rev1"],
        "new_control_fits": 0, "selection_rule": "diagnostic_comparison_only_no_release_or_per_dataset_routing",
        "limitations": LIMITATIONS,
    }


def code_inventory(directory):
    directory = Path(directory).resolve()
    return {str(path.resolve()): sha(path) for path in sorted(directory.rglob("*"))
            if path.is_file() and path.suffix in {".py", ".json"} and "__pycache__" not in path.parts}


def gpu_identity():
    result = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,driver_version",
        "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15, check=True)
    rows = [line.split(",") for line in result.stdout.splitlines() if line.strip()]
    selected = [list(map(str.strip, row)) for row in rows if row[0].strip() == "0"]
    require(len(selected) == 1 and len(selected[0]) == 5, "Expected one visible GPU at physical index0")
    index, uuid, name, memory, driver = selected[0]
    require(uuid == GPU_UUID and float(memory) >= 15000, "GPU identity or memory capacity differs")
    return {"index": int(index), "uuid": uuid, "name": name, "memory_total_mib": float(memory),
            "driver_version": driver, "cuda_visible_devices": "0"}


def resource_preflight(plan):
    import psutil
    require(15 in os.sched_getaffinity(0), "CPU15 affinity is unavailable")
    require(psutil.virtual_memory().available / 1024 ** 2 >= SETTINGS["memory_mb"] + 1024,
            "Insufficient currently available RAM for the independent GPU attempt")
    require(gpu_identity() == plan["gpu"], "GPU or driver changed after protocol freeze")


def validate_indices(split, constructor, case):
    require(split["seed"] == SETTINGS["seed"], "Inner split seed changed")
    require(split["source_train_sha256"] == case["input_sha256"]["data/train.csv"],
            "Inner split is bound to a different training file")
    names = ("train_indices", "valid_indices", "confirmation_indices", "excluded_indices")
    rows = [split[name] for name in names]
    require(all(isinstance(row, list) and all(type(i) is int for i in row) for row in rows),
            "Invalid split index arrays")
    flat = [i for row in rows for i in row]
    require(len(flat) == len(set(flat)), "Inner split overlaps or repeats rows")
    require(sorted(flat) == list(range(constructor["canonical_metadata"]["train_rows"])),
            "Inner split does not account for every training row")
    require(len(rows[0]) == constructor["split_info"]["n_train"]
            and len(rows[1]) == constructor["split_info"]["n_valid"]
            and len(rows[2]) == constructor["split_info"].get("n_confirmation", 0),
            "Inner split sizes differ from the constructor")


def freeze(args):
    output = args.output.resolve()
    require(not output.exists(), "Protocol already exists; do not overwrite or resume")
    require(sha(args.prior) == PRIOR_PLAN_SHA, "Only the exact frozen V30 study is permitted")
    modern, prior, _ = verify_prior(args.prior, full_runtime=True)
    modern.assert_process_namespace(prior)
    require(sha(SUPERSEDED_CPU_PLAN) == SUPERSEDED_CPU_PLAN_SHA, "Superseded CPU protocol changed")
    modules = {key: str(Path(value).resolve()) for key, value in read(args.modules_json).items()}
    require(set(modules) == set(CASES), "Exactly the two original task modules are required")
    code_root = Path(args.study_code).resolve().parent
    require(code_root == HERE and Path(args.study_code).is_file(), "The controller must be in this new study code directory")
    require(all(Path(value).is_file() and Path(value).is_relative_to(code_root) for value in modules.values()),
            "Research modules must be inside the new study code directory")
    constructors, splits = {}, {}
    for name in CASES:
        constructors[name] = copy.deepcopy(prior["contracts"]["v30_rev1"][name])
        constructor = read(constructors[name]["path"])
        split = constructor["common_split"]
        splits[name] = {"path": split["path"], "sha256": split["sha256"]}
        require(sha(split["path"]) == split["sha256"], "Constructor split seal changed")
        validate_indices(read(split["path"]), constructor, prior["cases"][name])
    source = Path(prior["preparation_path"]).parent / "source/v30_rev1"
    source_files = {path.name: sha(path) for path in sorted(source.glob("*.py"))}
    require(source_files == prior["archives"]["v30_rev1"]["source_files"], "Exact V30 source tree differs")
    frozen = code_inventory(code_root)
    for path in (ROOT / "requirements.txt", ROOT / "official/requirements.txt",
                 ROOT / "versions/v30_rev1_sequential/requirements.txt"):
        require(path.is_file(), "Required dependency specification missing")
        frozen[str(path.resolve())] = sha(path)
    options = read(args.configuration) if args.configuration else {}
    require(isinstance(options, dict), "Study configuration must be an object")
    runtime = gpu_runtime_identity(args.runtime_seal, prior["runtime_seal"], full=True)
    runtime_manifest = read(args.runtime_seal)
    plan = {
        **design(), "created_utc": utc(), "source_path": str(source.resolve()),
        "source_files": source_files, "study_code": str(Path(args.study_code).resolve()),
        "code_root": str(code_root), "modules": modules, "study_options": options,
        "cases": {name: copy.deepcopy(prior["cases"][name]) for name in CASES},
        "constructors": constructors, "splits": splits, "frozen_sha256": frozen,
        "python_executable": str(Path(sys.executable).absolute()), "python_binary_sha256": sha(sys.executable),
        "runtime_seal": runtime,
        "base_runtime_seal": copy.deepcopy(prior["runtime_seal"]),
        "runtime_difference": {"separate_research_clone": True, "old_runtime_modified": False,
                               "torch": runtime_manifest["torch"], "packages": runtime_manifest["packages"],
                               "installations_during_fits": False, "equal_runtime_to_agents": False},
        "host_namespace": copy.deepcopy(prior["host_namespace"]),
        "gpu": gpu_identity(),
        "predecessor": {"protocol": str(args.prior.resolve()), "plan_sha256": PRIOR_PLAN_SHA,
                        "runner": str(PRIOR_RUNNER), "runner_sha256": PRIOR_RUNNER_SHA,
                        "attempt_count": 4},
        "outer_results_read_for_design": False,
    }
    write_new(output, plan)
    verify(output)
    print(json.dumps({"protocol": str(output), "sha256": sha(output), "attempts": 2,
                      "fits_started": False, "outer_labels_read": False}))
    return 0


def verify(protocol, *, full_runtime=False):
    protocol = Path(protocol).resolve()
    plan = read(protocol)
    require(all(plan.get(key) == value for key, value in design().items()), "Frozen manual study design differs")
    require(sha(SUPERSEDED_CPU_PLAN) == SUPERSEDED_CPU_PLAN_SHA, "Superseded CPU protocol changed")
    prior_binding = plan["predecessor"]
    require(prior_binding == {"protocol": str(PRIOR_PLAN), "plan_sha256": PRIOR_PLAN_SHA,
            "runner": str(PRIOR_RUNNER), "runner_sha256": PRIOR_RUNNER_SHA, "attempt_count": 4},
            "Predecessor binding changed")
    require(sha(prior_binding["protocol"]) == PRIOR_PLAN_SHA, "Predecessor protocol changed")
    modern, prior, base = verify_prior(prior_binding["protocol"], full_runtime=full_runtime)
    require(plan["host_namespace"] == prior["host_namespace"], "Host identity differs from the live study")
    require(plan["gpu"]["uuid"] == GPU_UUID and plan["gpu"]["index"] == 0,
            "Frozen single-GPU identity differs")
    require(plan["base_runtime_seal"] == prior["runtime_seal"], "Old baseline runtime binding differs")
    require(gpu_runtime_identity(plan["runtime_seal"]["path"], prior["runtime_seal"], full=full_runtime)
            == plan["runtime_seal"], "Separate GPU runtime changed")
    runtime_manifest = read(plan["runtime_seal"]["path"])
    require(plan["runtime_difference"] == {"separate_research_clone": True, "old_runtime_modified": False,
             "torch": runtime_manifest["torch"], "packages": runtime_manifest["packages"],
             "installations_during_fits": False, "equal_runtime_to_agents": False}, "Runtime difference disclosure changed")
    require(str(Path(sys.executable).absolute()) == plan["python_executable"]
            and sha(sys.executable) == plan["python_binary_sha256"], "Use the exact new GPU research interpreter")
    require(plan["cases"] == {name: prior["cases"][name] for name in CASES}, "Case data or outer evaluator binding changed")
    require(set(plan["modules"]) == set(plan["constructors"]) == set(plan["splits"]) == set(CASES),
            "Manual task set changed")
    code_root = Path(plan["code_root"])
    require(code_root == HERE, "New code root differs")
    actual_code = code_inventory(code_root)
    require(actual_code == {name: value for name, value in plan["frozen_sha256"].items()
                            if Path(name).is_relative_to(code_root)}, "Research code inventory changed")
    for path, expected in plan["frozen_sha256"].items():
        require(sha(path) == expected, "Frozen file changed: " + path)
    require(str(Path(plan["study_code"]).resolve()) in actual_code, "Controller is not sealed")
    require(all(str(Path(path).resolve()) in actual_code for path in plan["modules"].values()),
            "Research module is not sealed")
    source = Path(plan["source_path"])
    expected_source = Path(prior["preparation_path"]).parent / "source/v30_rev1"
    require(source == expected_source.resolve(), "Source path differs from the constructor source")
    require({p.name: sha(p) for p in sorted(source.glob("*.py"))} == plan["source_files"]
            == prior["archives"]["v30_rev1"]["source_files"], "Frozen agent source changed")
    for name in CASES:
        record = plan["constructors"][name]
        require(record == prior["contracts"]["v30_rev1"][name] and sha(record["path"]) == record["sha256"],
                "Constructor contract changed")
        constructor = read(record["path"])
        require(plan["splits"][name] == {k: constructor["common_split"][k] for k in ("path", "sha256")},
                "Inner split path binding changed")
        require(sha(plan["splits"][name]["path"]) == plan["splits"][name]["sha256"], "Inner split bytes changed")
        validate_indices(read(plan["splits"][name]["path"]), constructor, plan["cases"][name])
    return plan, modern, prior, base


def predecessor_ready(plan, modern, prior, base, *, verify_artifacts=True):
    """Read only process and terminal metadata until all sixteen old fits end."""
    modern.assert_process_namespace(plan)
    # This verifies the older V29 twelve-attempt/process barrier as well.
    if not modern.predecessor_ready(prior, verify_artifacts=verify_artifacts):
        return False
    root = Path(plan["predecessor"]["protocol"]).parent
    old = modern.legacy()
    queue_path = root / "queued_launch.json"
    require(queue_path.is_file(), "V30 has no registered queue; cannot bypass it")
    records = [read(queue_path)]
    records += [read(path) for path in root.glob("detached_launch_*.json")]
    jobs = [read(path) for path in (root / "launch_records").glob("*.json") if ".intent." not in path.name]
    records += jobs
    for record in records:
        require(record.get("plan_sha256") == PRIOR_PLAN_SHA, "V30 process registry protocol changed")
        identity = record.get("process")
        require(isinstance(identity, dict) and type(identity.get("pid")) is int
                and isinstance(identity.get("start_ticks"), str), "V30 registry lacks exact process identity")
    if any(old.active_process(record) for record in records):
        return False
    if (root / "queue_failed.json").is_file() and not (root / "all_phase_completed.json").is_file():
        failure = read(root / "queue_failed.json")
        raise RuntimeError("V30 queue failed before the four terminal receipts: " + str(failure.get("cause", failure.get("error_type", "unknown"))))
    require(len(jobs) == 4 and {record.get("job", {}).get("case") for record in jobs} == set(prior["cases"]),
            "V30 exited without all four registered attempts; no automatic recovery")
    marker_path = root / "all_phase_completed.json"
    require(marker_path.is_file(), "V30 exited without terminal completion marker")
    marker = read(marker_path)
    require(marker.get("all_phase_attempts_completed") is True and marker.get("attempt_count") == 4,
            "V30 completion marker differs")
    for job in prior["schedule"]:
        receipt = read(root / "runs" / job["arm"] / job["case"] / "harness_receipt.json")
        require(receipt.get("completed") is True and receipt.get("plan_sha256") == PRIOR_PLAN_SHA
                and receipt.get("job") == job, "V30 terminal receipt differs")
    if verify_artifacts:
        outcomes = modern.completed(plan["predecessor"]["protocol"], prior, base)
        require(set(outcomes) == {"v30_rev1/" + name for name in prior["cases"]}, "V30 completed inventory differs")
    return True


def child_environment(plan):
    # In particular, no provider credentials are inherited by the references.
    allowed = {"PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "LD_LIBRARY_PATH"}
    env = {key: value for key, value in os.environ.items() if key in allowed}
    env.update({"PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "PYTHONNOUSERSITE": "1",
                "PYTHONPATH": os.pathsep.join((plan["code_root"], plan["source_path"])),
                "FRANKEN_LLM": "0", "FRANKEN_LLM_TOOLKIT": "1", "TOKENIZERS_PARALLELISM": "false",
                "CUDA_VISIBLE_DEVICES": str(plan.get("cuda_visible_devices", "0"))})
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[key] = str(plan["settings"]["threads"])
    return env


def _low_priority(cpus):
    os.sched_setaffinity(0, set(cpus))
    current = os.getpriority(os.PRIO_PROCESS, 0)
    if current < 19:
        os.nice(19 - current)


def _child_setup(cpus):
    import ctypes
    _low_priority(cpus)
    parent = os.getppid()
    libc = ctypes.CDLL(None)
    if libc.prctl(1, signal.SIGKILL) != 0:
        raise RuntimeError("Cannot install parent-death signal")
    if os.getppid() != parent:
        os.kill(os.getpid(), signal.SIGKILL)


def sample_tree(item, psutil):
    processes = {}
    try:
        parent = psutil.Process(item["process"].pid)
        for process in [parent, *parent.children(recursive=True)]:
            try:
                processes[(process.pid, process.create_time())] = process
            except (psutil.NoSuchProcess, psutil.ZombieProcess):
                pass
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        pass
    item["known_processes"].update(processes)
    rss = 0
    live = []
    for key, process in list(item["known_processes"].items()):
        try:
            if process.is_running() and process.create_time() == key[1] and process.status() != psutil.STATUS_ZOMBIE:
                rss += process.memory_info().rss
                live.append(process)
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            pass
    item["peak_rss_mb"] = max(item["peak_rss_mb"], rss / 1024 ** 2)
    return live, rss / 1024 ** 2


def terminate_tree(item, psutil):
    live, _ = sample_tree(item, psutil)
    # Stop the controller first to stop new child creation; descendants can
    # have their own process sessions, so killing only its group is insufficient.
    live.sort(key=lambda process: process.pid != item["process"].pid)
    for process in live:
        try:
            process.terminate()
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            pass
    _, survivors = psutil.wait_procs(live, timeout=2)
    for process in survivors:
        try:
            process.kill()
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            pass
    psutil.wait_procs(survivors, timeout=2)
    item["process"].wait(timeout=5)


def contained_file(value, directory, description):
    path = Path(value).resolve()
    require(path.is_relative_to(directory.resolve()) and path.is_file(), description + " must be a file inside its attempt")
    return path


def finish_attempt(item, plan, protocol, psutil):
    directory = item["directory"]
    live, _ = sample_tree(item, psutil)
    orphans = [process for process in live if process.pid != item["process"].pid]
    if orphans:
        item["failure"] = item["failure"] or "descendant_processes_outlived_controller"
        terminate_tree(item, psutil)
    code = item["process"].poll()
    receipt_path = directory / "receipt.json"
    if not receipt_path.is_file():
        write_new(receipt_path, {"case": item["case"], "plan_sha256": sha(protocol),
            "completed": True, "passed": False, "error": item["failure"] or f"controller_exited_without_receipt_returncode_{code}",
            "wall_seconds": time.monotonic() - item["started"], "prediction_path": None,
            "prediction_sha256": None, "internal_summary_path": None,
            "outer_labels_read": False, "retry_or_fallback": False, "receipt_origin": "supervisor_after_terminal_failure"})
    checks = {"returncode_zero": code == 0, "resource_limits": item["failure"] is None}
    bindings = {}
    try:
        receipt = read(receipt_path)
        checks["terminal_worker_receipt"] = receipt.get("completed") is True
        checks["protocol_binding"] = receipt.get("plan_sha256") == sha(protocol) and receipt.get("case") == item["case"]
        checks["worker_passed"] = receipt.get("passed") is True
        checks["no_outer_access_or_retry"] = receipt.get("outer_labels_read") is False and receipt.get("retry_or_fallback") is False
        checks["finite_wall_seconds"] = isinstance(receipt.get("wall_seconds"), (int, float)) and math.isfinite(receipt["wall_seconds"])
        if receipt.get("prediction_path"):
            prediction = contained_file(receipt["prediction_path"], directory, "Prediction")
            bindings["prediction_path"] = str(prediction)
            bindings["prediction_sha256"] = sha(prediction)
            checks["prediction_hash"] = receipt.get("prediction_sha256") == bindings["prediction_sha256"]
        else:
            checks["prediction_hash"] = False
        if receipt.get("internal_summary_path"):
            summary = contained_file(receipt["internal_summary_path"], directory, "Internal summary")
            bindings["internal_summary_path"] = str(summary)
            bindings["internal_summary_sha256"] = sha(summary)
        else:
            checks["internal_summary_available"] = False
    except Exception as exc:
        item["failure"] = item["failure"] or safe_error(exc)
        checks["receipt_valid"] = False
    write_new(directory / "supervisor_status.json", {
        "case": item["case"], "plan_sha256": sha(protocol), "completed": True, "passed": all(checks.values()),
        "checks": checks, "error": item["failure"], "returncode": code, "receipt_sha256": sha(receipt_path),
        "resource_usage": {"wall_seconds": time.monotonic() - item["started"], "peak_rss_mb": item["peak_rss_mb"],
                           "cpu_affinity": item["cpus"], "memory_limit_mb": plan["settings"]["memory_mb"],
                           "cpu_nice": plan["cpu_nice"], "execution_device": plan["execution_device"],
                           "gpu": plan["gpu"], "equal_compute_to_agents": False,
                           "minimum_host_available_memory_mib": MIN_HOST_AVAILABLE_MIB,
                           "observed_minimum_host_available_mib": item.get("min_host_available_mb"),
                           "seconds": plan["settings"]["seconds"], "publication_grace_seconds": PUBLICATION_GRACE_SECONDS},
        "completed_utc": utc(), "outer_labels_read": False, "automatic_retry": False, **bindings})
    item["log"].close()


def execute_cases(plan, protocol, modern):
    import psutil
    root = Path(protocol).resolve().parent
    resource_preflight(plan)
    write_new(root / "all_phase_started.json", {"plan_sha256": sha(protocol), "created_utc": utc(),
              "start_gate": plan["start_gate"], "predecessor_completion_required_to_start": False,
              "gpu": plan["gpu"], "concurrency": 1, "outer_labels_read": False})
    active = []
    try:
        for index, name in enumerate(CASES):
            # One GPU is never shared by the two research studies.  Their
            # separate hour ceilings start only when each controller launches.
            resource_preflight(plan)
            directory = root / "runs" / name
            directory.mkdir(parents=True, exist_ok=False)
            cpus = plan["cpu_pools"][index]
            command = [plan["python_executable"], plan["study_code"], "--protocol", str(Path(protocol).resolve()), "--case", name]
            write_new(directory / "launch_intent.json", {"case": name, "plan_sha256": sha(protocol),
                      "created_utc": utc(), "cpu_affinity": cpus, "cpu_nice": 19,
                      "execution_device": "cuda", "gpu": plan["gpu"], "automatic_retry": False})
            log = (directory / "controller.log").open("xb")
            started = time.monotonic()
            process = subprocess.Popen(command, cwd=ROOT, env=child_environment(plan), start_new_session=True,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                preexec_fn=lambda pool=cpus: _child_setup(pool))
            identity = modern.legacy().process_identity(process.pid)
            item = {"case": name, "directory": directory, "cpus": cpus, "process": process, "log": log,
                    "started": started, "known_processes": {}, "peak_rss_mb": 0., "failure": None}
            active.append(item)
            require(identity is not None, "Controller exited before process registration")
            write_new(directory / "process_metadata.json", {"case": name, "plan_sha256": sha(protocol),
                      "process": identity, "host_namespace": plan["host_namespace"], "created_utc": utc(),
                      "cpu_affinity": cpus, "cpu_nice": 19, "execution_device": "cuda",
                      "gpu": plan["gpu"], "automatic_retry": False})
            while active:
                _, rss = sample_tree(item, psutil)
                available_mb = psutil.virtual_memory().available / 1024 ** 2
                item["min_host_available_mb"] = min(item.get("min_host_available_mb", float("inf")), available_mb)
                elapsed = time.monotonic() - item["started"]
                if item["process"].poll() is None:
                    if available_mb < plan["minimum_host_available_memory_mib"]:
                        item["failure"] = "host_available_ram_below_8192_mib"
                    elif rss > plan["settings"]["memory_mb"]:
                        item["failure"] = "aggregate_rss_limit_exceeded"
                    elif elapsed > plan["settings"]["seconds"] + PUBLICATION_GRACE_SECONDS:
                        item["failure"] = "wall_deadline_exceeded"
                    if item["failure"]:
                        terminate_tree(item, psutil)
                if item["process"].poll() is not None:
                    finish_attempt(item, plan, protocol, psutil)
                    active.remove(item)
                if active:
                    time.sleep(.5)
    except BaseException:
        for item in active:
            item["failure"] = item["failure"] or "supervisor_exception"
            try:
                terminate_tree(item, psutil)
                finish_attempt(item, plan, protocol, psutil)
            except Exception:
                pass
        raise
    outcomes = manual_completed(protocol, plan, require_marker=False)
    write_new(root / "all_phase_completed.json", {"plan_sha256": sha(protocol), "completed_utc": utc(),
        "attempt_count": 2, "all_phase_attempts_completed": True, "outer_labels_read": False,
        "receipt_sha256": {name: outcome["receipt_sha256"] for name, outcome in outcomes.items()},
        "supervisor_sha256": {name: outcome["supervisor_sha256"] for name, outcome in outcomes.items()}})


def manual_completed(protocol, plan, *, require_marker=True):
    root = Path(protocol).resolve().parent
    outcomes = {}
    modern = prior_module()
    for name in CASES:
        directory = root / "runs" / name
        receipt_path, status_path = directory / "receipt.json", directory / "supervisor_status.json"
        receipt, status = read(receipt_path), read(status_path)
        require(receipt.get("completed") is True and status.get("completed") is True,
                "Both manual attempts must have terminal receipts")
        require(receipt.get("case") == status.get("case") == name
                and receipt.get("plan_sha256") == status.get("plan_sha256") == sha(protocol), "Manual terminal binding differs")
        require(status["receipt_sha256"] == sha(receipt_path), "Worker receipt changed after termination")
        require(status.get("passed") == all(status.get("checks", {"missing": False}).values()), "Supervisor qualification differs")
        process_path = directory / "process_metadata.json"
        if process_path.is_file():
            metadata = read(process_path)
            require(metadata["plan_sha256"] == sha(protocol) and metadata["host_namespace"] == plan["host_namespace"],
                    "Manual process binding differs")
            require(not modern.legacy().active_process(metadata), "A manual worker is still active")
        for field in ("prediction", "internal_summary"):
            if status.get(field + "_path"):
                path = contained_file(status[field + "_path"], directory, field)
                require(sha(path) == status[field + "_sha256"], "Published manual artifact changed")
        outcomes[name] = {"receipt": receipt, "supervisor": status, "receipt_sha256": sha(receipt_path),
                          "supervisor_sha256": sha(status_path)}
    if require_marker:
        marker = read(root / "all_phase_completed.json")
        require(marker.get("plan_sha256") == sha(protocol) and marker.get("attempt_count") == 2
                and marker.get("all_phase_attempts_completed") is True, "Manual completion marker differs")
        require(marker["receipt_sha256"] == {name: row["receipt_sha256"] for name, row in outcomes.items()}
                and marker["supervisor_sha256"] == {name: row["supervisor_sha256"] for name, row in outcomes.items()},
                "Terminal marker does not bind both attempts")
    return outcomes


def queue(args):
    protocol = args.protocol.resolve()
    root = protocol.parent
    with (root / ".queue.lock").open("a") as lease:
        fcntl.flock(lease.fileno(), fcntl.LOCK_EX)
        plan, modern, prior, base = verify(protocol)
        modern.assert_process_namespace(plan)
        registered = read(root / "queued_launch.json")
        require(registered.get("process") == modern.legacy().process_identity(os.getpid())
                and registered.get("plan_sha256") == sha(protocol), "Only the registered queue may execute")
        require(not any((root / name).exists() for name in
                        ("queue_started.json", "evaluation_wait_started.json", "all_phase_started.json", "queue_failed.json", "queue_completed.json")),
                "Queue already attempted; no resume or retry")
        try:
            write_new(root / "queue_started.json", {"plan_sha256": sha(protocol), "created_utc": utc(),
                "process": modern.legacy().process_identity(os.getpid()), "predecessor_required_to_start": False,
                "start_gate": plan["start_gate"], "execution_device": "cuda",
                "fits_started": 0, "provider_calls": 0, "outer_labels_read": False})
            plan, modern, prior, base = verify(protocol, full_runtime=True)
            execute_cases(plan, protocol, modern)
            # Training is independent.  Only reporting outer quality is gated
            # by the previously registered studies and both new terminal fits.
            write_new(root / "evaluation_wait_started.json", {"plan_sha256": sha(protocol), "created_utc": utc(),
                "manual_terminal_receipts": 2, "required_old_attempts": 16, "outer_labels_read": False})
            while not predecessor_ready(plan, modern, prior, base, verify_artifacts=False):
                time.sleep(30)
            require(predecessor_ready(plan, modern, prior, base), "Predecessor artifact/process barrier incomplete for outer evaluation")
            result = evaluate(argparse.Namespace(protocol=protocol))
            write_new(root / "queue_completed.json", {"plan_sha256": sha(protocol), "completed_utc": utc(),
                "comparison_sha256": sha(root / "comparison.json"), "exit_status": result, "automatic_retry": False})
            return result
        except Exception as exc:
            write_new(root / "queue_failed.json", {"plan_sha256": sha(protocol), "created_utc": utc(),
                "error_type": type(exc).__name__, "cause": safe_error(exc), "automatic_retry": False,
                "requires_manual_inspection": True})
            raise RuntimeError("Manual research queue failed; immutable cause saved; no retry") from None


def launch(args):
    protocol = args.protocol.resolve()
    root = protocol.parent
    plan, modern, _, _ = verify(protocol)
    modern.assert_process_namespace(plan)
    with (root / ".launch.lock").open("a") as lease:
        fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not any((root / name).exists() for name in
                        ("queue_launch_intent.json", "queued_launch.json", "all_phase_started.json", "evaluation_started.json")),
                "Already launched or unresolved launch intent; no duplicate or retry")
        with (root / ".queue.lock").open("a") as worker_lease:
            fcntl.flock(worker_lease.fileno(), fcntl.LOCK_EX)
            write_new(root / "queue_launch_intent.json", {"plan_sha256": sha(protocol), "runner_sha256": sha(__file__),
                "created_utc": utc(), "automatic_retry": False})
            command = [plan["python_executable"], str(Path(__file__).resolve()), "queue", "--protocol", str(protocol)]
            with (root / "queue.log").open("xb") as log:
                process = subprocess.Popen(command, cwd=ROOT, env=child_environment(plan), start_new_session=True,
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    preexec_fn=lambda: _low_priority([15]))
            identity = modern.legacy().process_identity(process.pid)
            require(identity is not None, "Queue exited before process registration")
            write_new(root / "queued_launch.json", {"plan_sha256": sha(protocol), "runner_sha256": sha(__file__),
                "process": identity, "host_namespace": plan["host_namespace"], "created_utc": utc(),
                "predecessor_plan_sha256": PRIOR_PLAN_SHA, "credentials_saved": False,
                "start_gate": plan["start_gate"], "cpu_affinity": [15], "cpu_nice": 19,
                "execution_device": "cuda", "gpu": plan["gpu"],
                "outer_labels_read": False, "automatic_retry": False})
    print(json.dumps({"queued": True, "pid": process.pid, "attempts": 2, "seconds_per_attempt": 3600,
                      "execution_device": "cuda", "concurrency": 1,
                      "starts_independently_now": True, "outer_evaluation_waits_for_old_terminal_and_processes": 16,
                      "new_control_fits": 0, "equal_compute_to_agents": False}))
    return 0


def _historical_results_local(plan, modern, prior, base):
    """Call only after the full old + new receipt/process barrier."""
    root = Path(plan["predecessor"]["protocol"]).parent
    comparison = read(root / "comparison.json")
    outcomes = modern.completed(plan["predecessor"]["protocol"], prior, base)
    require(comparison.get("plan_sha256") == PRIOR_PLAN_SHA and comparison.get("attempt_count") == 4
            and comparison.get("all_sixteen_terminal_before_new_outer_read") is True,
            "Stored V30 comparison provenance differs")
    marker = read(root / "evaluation_started.json")
    require(marker.get("plan_sha256") == PRIOR_PLAN_SHA
            and marker.get("receipt_sha256") == {key: row["receipt_sha256"] for key, row in outcomes.items()},
            "Stored V30 evaluation receipt binding differs")
    older, older_binding = modern.load_control_comparison(prior)
    old_cases = {row["case"]: row for row in older["cases"]}
    rows = {row["case"]: row for row in comparison["cases"]}
    require(set(rows) == set(prior["cases"]), "Stored V30 task set differs")
    for name in CASES:
        value = rows[name]["arms"]["v30_rev1"]
        saved = outcomes["v30_rev1/" + name]
        require(value["receipt_sha256"] == saved["receipt_sha256"]
                and value["prediction_sha256"] == saved["receipt"]["prediction_sha256"], "V30 result binding differs")
        modern.validate_control_status(value, saved, rows[name]["metric"], modern.legacy())
        for arm in ("v22", "v28"):
            require(rows[name]["arms"][arm] == old_cases[name]["arms"][arm], "Historical control was changed or healed")
    return rows, {"available": True, "path": str(root / "comparison.json"), "sha256": sha(root / "comparison.json"),
                  "evaluation_marker_sha256": sha(root / "evaluation_started.json"), "older_controls": older_binding,
                  "new_control_fits": 0}


def historical_results(plan, modern, prior, base, *, protocol):
    value = _old_runtime_call(protocol, mode="historical")
    require(set(value) == {"rows", "binding"}, "Historical comparison response differs")
    return value["rows"], value["binding"]


def score_manual(case, receipt):
    import numpy as np
    import pandas as pd
    from sklearn.metrics import f1_score, mean_squared_error
    require(sha(case["evaluator_path"]) == case["evaluator_sha256"], "Sealed evaluator changed")
    meta = case["metadata"]
    test = pd.read_csv(Path(case["path"]) / "data/test.csv")
    prediction = pd.read_csv(receipt["prediction_path"])
    id_columns, output_columns = meta["id_columns"], meta["output_columns"]
    require(list(prediction.columns) == output_columns and len(prediction) == len(test), "Submission columns or row count differ")
    require(len(id_columns) == 1, "Exact original cases require one identifier column")
    identifier = id_columns[0]
    require(prediction[identifier].is_unique and test[identifier].is_unique, "Prediction or test IDs repeat")
    require(np.array_equal(prediction[identifier].astype(str).to_numpy(), test[identifier].astype(str).to_numpy()),
            "Submission identifiers or row order differ")
    with np.load(case["evaluator_path"], allow_pickle=False) as data:
        truth, ids = data["y_true"], data["row_ids"].astype(str)
    require(np.array_equal(ids, test[identifier].astype(str).to_numpy()), "Outer evaluator IDs differ")
    values = prediction[meta["output_column"]].to_numpy()
    if meta["metric"] == "rmse":
        require(np.isfinite(values.astype(float)).all(), "Nonfinite regression prediction")
        result = float(math.sqrt(mean_squared_error(truth.astype(float), values.astype(float))))
    elif meta["metric"] == "macro_f1":
        labels = list(meta["class_labels"])
        require(set(map(str, values)) <= set(labels), "Unknown classification output label")
        require(set(map(str, truth)) <= set(labels), "Outer classification labels differ from fixed class order")
        result = float(f1_score(truth.astype(str), values.astype(str), labels=labels, average="macro", zero_division=0))
    else:
        raise ValueError("Unexpected task metric")
    require(math.isfinite(result), "Nonfinite outer metric")
    return {meta["metric"]: result}


def evaluate(args):
    protocol = args.protocol.resolve()
    plan, modern, prior, base = verify(protocol, full_runtime=True)
    require(predecessor_ready(plan, modern, prior, base), "Old attempts are incomplete or active")
    outcomes = manual_completed(protocol, plan)
    root = protocol.parent
    write_new(root / "evaluation_started.json", {"plan_sha256": sha(protocol), "created_utc": utc(),
        "all_eighteen_terminal_before_outer_read": True, "predecessor_plan_sha256": PRIOR_PLAN_SHA,
        "receipt_sha256": {name: row["receipt_sha256"] for name, row in outcomes.items()},
        "supervisor_sha256": {name: row["supervisor_sha256"] for name, row in outcomes.items()}})
    # The first outer-result or label reads occur strictly below this marker.
    try:
        historical, binding = historical_results(plan, modern, prior, base, protocol=protocol)
    except Exception as exc:
        historical, binding = {}, {"available": False, "reason": safe_error(exc), "new_control_fits": 0}
    rows = []
    for name in CASES:
        case = plan["cases"][name]
        saved = outcomes[name]
        receipt, status = saved["receipt"], saved["supervisor"]
        metrics, scoring_error = {}, None
        if status.get("checks", {}).get("prediction_hash") is True:
            try:
                metrics = score_manual(case, receipt)
            except Exception as exc:
                scoring_error = safe_error(exc)
        passed = status["passed"] and bool(metrics) and scoring_error is None
        manual = {"passed": passed, "outer_metrics": metrics,
            "metrics_status": ("qualified_manual_gpu_execution" if passed else "diagnostic_unqualified") if metrics else "unavailable",
            "execution_device": "cuda", "equal_compute_to_agents": False,
            "live_llm": False, "error": receipt.get("error"), "supervisor_error": status.get("error"),
            "scoring_error": scoring_error, "resource_usage": status["resource_usage"],
            "receipt_sha256": saved["receipt_sha256"], "supervisor_sha256": saved["supervisor_sha256"],
            "prediction_sha256": status.get("prediction_sha256"), "internal_summary_path": status.get("internal_summary_path"),
            "split_sha256": plan["splits"][name]["sha256"]}
        arms = {"manual": manual}
        for arm in plan["historical_control_arms"]:
            arms[arm] = copy.deepcopy(historical[name]["arms"][arm]) if name in historical else {
                "passed": False, "outer_metrics": {}, "metrics_status": "unavailable", "error": binding.get("reason")}
        metric = case["metadata"]["metric"]
        deltas = {}
        for arm in plan["historical_control_arms"]:
            left, right = metrics.get(metric), arms[arm]["outer_metrics"].get(metric)
            if left is not None and right is not None:
                gain = right - left if metric == "rmse" else left - right
                error = right if metric == "rmse" else 1. - right
                deltas[arm] = {"metric_gain": gain, "normalized_error_gain": gain / max(error, 1e-12),
                    "qualified_pair": passed and arms[arm].get("metrics_status") == "qualified_live_llm",
                    "equal_compute": False,
                    "scope": "gpu_manual_vs_cpu_agent_resource_unmatched_not_causal_tool_attribution"}
            else:
                deltas[arm] = {"metric_gain": None, "normalized_error_gain": None, "qualified_pair": False}
        rows.append({"case": name, "metric": metric, "scope": "previously_exposed_development_diagnostic",
                     "arms": arms, "manual_gain_vs_agent": deltas})
    output = {"schema_version": 1, "purpose": PURPOSE, "plan_sha256": sha(protocol), "created_utc": utc(),
        "all_eighteen_terminal_before_outer_read": True, "settings": plan["settings"], "attempt_count": 2,
        "execution_device": "cuda", "gpu": plan["gpu"], "equal_compute_to_agents": False,
        "runtime_seal": plan["runtime_seal"], "runtime_difference": plan["runtime_difference"],
        "control_comparison": binding, "cases": rows, "limitations": LIMITATIONS,
        "passed_attempts": sum(row["arms"]["manual"]["passed"] for row in rows),
        "production_selection": None, "new_control_fits": 0}
    write_new(root / "comparison.json", output)
    print(json.dumps({"comparison": str(root / "comparison.json"), "passed_attempts": output["passed_attempts"]}))
    return 0 if output["passed_attempts"] == 2 and binding["available"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser("freeze")
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--prior", type=Path, default=PRIOR_PLAN)
    command.add_argument("--modules-json", type=Path, required=True)
    command.add_argument("--study-code", type=Path, default=HERE / "study.py")
    command.add_argument("--runtime-seal", type=Path, required=True)
    command.add_argument("--configuration", type=Path)
    for name in ("verify", "launch", "queue", "evaluate"):
        command = sub.add_parser(name)
        command.add_argument("--protocol", type=Path, required=True)
        if name == "verify":
            command.add_argument("--full-runtime", action="store_true")
    args = parser.parse_args()
    if args.command == "verify":
        verify(args.protocol, full_runtime=args.full_runtime)
        print(json.dumps({"verified": True, "protocol_sha256": sha(args.protocol), "outer_labels_read": False}))
        return 0
    return globals()[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
