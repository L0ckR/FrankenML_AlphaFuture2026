"""Process supervision and Linux isolation for generated feature transforms.

The model worker is trusted application code. Generated Python is executed only
after an OS restriction has succeeded. The feature-only subprocess uses a
seccomp syscall allowlist after loading *only feature frames*, never labels.
It returns JSON, not a pickle that could execute code when read by its parent.
"""
from __future__ import annotations

import ctypes
import errno
import io
import json
import math
import os
from pathlib import Path
import platform
import selectors
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable

try:
    import psutil as _psutil
except ImportError:
    _psutil = None


class IsolationUnavailable(RuntimeError):
    pass


def _architecture() -> tuple[str, int, int]:
    arch = platform.machine().lower()
    if arch in {"x86_64", "amd64"}:
        return "x86_64", 0xC000003E, 317
    if arch in {"aarch64", "arm64"}:
        return "aarch64", 0xC00000B7, 277
    raise IsolationUnavailable(f"Unsupported seccomp architecture: {arch}")


class _SockFilter(ctypes.Structure):
    _fields_ = [("code", ctypes.c_ushort), ("jt", ctypes.c_ubyte),
                ("jf", ctypes.c_ubyte), ("k", ctypes.c_uint32)]


class _SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.POINTER(_SockFilter))]


def _set_filter(syscalls: set[int], allowlist: bool) -> None:
    """Install an inherited, thread-synchronized BPF filter, or raise."""
    arch, audit_arch, seccomp_nr = _architecture()
    deny = 0x00050000 | errno.EPERM  # SECCOMP_RET_ERRNO
    allow = 0x7FFF0000
    instructions = [
        _SockFilter(0x20, 0, 0, 4),  # seccomp_data.arch
        _SockFilter(0x15, 1, 0, audit_arch),
        _SockFilter(0x06, 0, 0, 0x80000000),  # unknown ABI: kill process
        _SockFilter(0x20, 0, 0, 0),  # seccomp_data.nr
    ]
    if arch == "x86_64":
        instructions += [_SockFilter(0x45, 0, 1, 0x40000000),
                         _SockFilter(0x06, 0, 0, deny)]  # reject x32 ABI
    for number in sorted(syscalls):
        instructions += [_SockFilter(0x15, 0, 1, number),
                         _SockFilter(0x06, 0, 0, allow if allowlist else deny)]
    instructions.append(_SockFilter(0x06, 0, 0, deny if allowlist else allow))
    array = (_SockFilter * len(instructions))(*instructions)
    program = _SockFprog(len(array), array)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
        raise IsolationUnavailable(f"no_new_privs: {os.strerror(ctypes.get_errno())}")
    # TSYNC is essential when numpy or another library has already made threads.
    result = libc.syscall(seccomp_nr, 1, 1, ctypes.byref(program))
    if result != 0:
        error = os.strerror(ctypes.get_errno()) if result < 0 else f"thread {result} cannot synchronize"
        raise IsolationUnavailable(f"seccomp TSYNC: {error}")


def _deny_network_and_process_inspection(allow_process_cleanup: bool = True) -> None:
    arch, _, _ = _architecture()
    if arch == "x86_64":
        blocked = {
            41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
            101, 165, 166, 155, 272, 298, 304, 308, 310, 311, 321, 323,
            424, 425, 426, 427, 434, 438, 440, 448,
        }
    else:
        blocked = {
            198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210,
            211, 212, 117, 39, 40, 41, 97, 241, 265, 268, 270, 271, 280,
            282, 424, 425, 426, 427, 434, 438, 440, 448,
        }
    if not allow_process_cleanup:
        blocked |= {62, 109, 112, 200, 234} if arch == "x86_64" else {129, 130, 131, 154, 157}
    _set_filter(blocked, allowlist=False)


def _feature_syscalls() -> set[int]:
    """No path lookup, file opening, sockets, IPC, fork, exec or inspection.

    Existing descriptors are confined to stdin/stdout/stderr and an output file
    opened by the trusted parent. Memory and numeric runtime operations remain.
    """
    arch, _, _ = _architecture()
    if arch == "x86_64":
        return {
            0, 1, 3, 5, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20,
            24, 25, 28, 35, 39, 60, 63, 74, 75, 97, 102, 104, 107,
            108, 186, 202, 204, 218, 219, 228, 229, 230, 231, 318, 324, 334,
        }
    return {
        57, 62, 63, 64, 65, 66, 67, 68, 80, 82, 83, 93, 94, 96,
        98, 101, 113, 114, 115, 123, 124, 128, 134, 135, 139, 160,
        163, 172, 174, 175, 176, 177, 178, 214, 215, 216, 222, 226,
        233, 278, 283, 293,
    }


def _landlock_abi() -> tuple[int, str]:
    if sys.platform != "linux":
        return 0, "Linux is required"
    try:
        _architecture()
        libc = ctypes.CDLL(None, use_errno=True)
        result = libc.syscall(444, 0, 0, 1)
        return (int(result), "") if result > 0 else (0, os.strerror(ctypes.get_errno()))
    except Exception as exc:
        return 0, str(exc)


def _install_landlock(work_dir: Path, package_root: Path) -> int:
    abi, reason = _landlock_abi()
    if abi < 3:
        # ABI 3 adds TRUNCATE: older versions cannot protect existing files
        # completely from arbitrary generated code.
        raise IsolationUnavailable(f"Landlock ABI >=3 required; got {abi}: {reason}")
    libc = ctypes.CDLL(None, use_errno=True)
    handled = (1 << 15) - 1  # filesystem rights through TRUNCATE

    class Ruleset(ctypes.Structure):
        _fields_ = [("handled_access_fs", ctypes.c_uint64)]

    class PathRule(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]

    attr = Ruleset(handled)
    ruleset_fd = libc.syscall(444, ctypes.byref(attr), ctypes.sizeof(attr), 0)
    if ruleset_fd < 0:
        raise IsolationUnavailable(f"landlock_create_ruleset: {os.strerror(ctypes.get_errno())}")
    read_rights = (1 << 0) | (1 << 2) | (1 << 3)
    permitted: dict[Path, int] = {}

    def add(path: Path | str, rights: int) -> None:
        path = Path(path).resolve()
        if path.exists():
            permitted[path] = permitted.get(path, 0) | rights

    # Only runtime libraries, never a broad /workspace, /root, /tmp or /proc.
    for prefix in {Path(sys.prefix), Path(sys.base_prefix)}:
        add(prefix / "lib", read_rights)
        add(prefix / "lib64", read_rights)
    for path in ("/usr/lib", "/usr/lib64", "/usr/local/lib", "/lib", "/lib64"):
        add(path, read_rights)
    add(Path(sys.executable), read_rights)
    # Source files share the task directory in the platform's flat layout.
    # Allow module discovery and reading only these Python sources, without
    # granting read access to the neighboring task data or run artifacts.
    add(package_root, (1 << 3))  # READ_DIR only, not READ_FILE
    for module_path in package_root.glob("frankenml_*.py"):
        if module_path.is_file() and not module_path.is_symlink():
            add(module_path, (1 << 2))  # READ_FILE for trusted source modules
    add(work_dir, handled)
    for path in ("/etc/ld.so.cache", "/etc/localtime", "/dev/urandom", "/dev/random"):
        add(path, (1 << 2))
    # CatBoost reads its own RSS during fitting. Resolve /proc/self in this
    # worker and grant this one read-only file, not the process directory
    # (which also contains environ, mem, fd and other sensitive interfaces).
    add("/proc/self/statm", (1 << 2))
    for path in ("/dev/null", "/dev/zero"):
        add(path, (1 << 1) | (1 << 2))
    try:
        for path, rights in permitted.items():
            fd = os.open(path, getattr(os, "O_PATH", 0) | os.O_CLOEXEC)
            try:
                if not path.is_dir():
                    rights &= (1 << 0) | (1 << 1) | (1 << 2) | (1 << 14)
                rule = PathRule(rights, fd)
                if libc.syscall(445, ruleset_fd, 1, ctypes.byref(rule), 0) != 0:
                    raise IsolationUnavailable(f"landlock_add_rule: {os.strerror(ctypes.get_errno())}")
            finally:
                os.close(fd)
        if libc.prctl(38, 1, 0, 0, 0) != 0 or libc.syscall(446, ruleset_fd, 0) != 0:
            raise IsolationUnavailable(f"landlock_restrict_self: {os.strerror(ctypes.get_errno())}")
    finally:
        os.close(ruleset_fd)
    return abi


def install_worker_isolation(work_dir: Path, package_root: Path,
                             generated_code: bool = False) -> dict:
    """Call in worker before opening task files or executing generated code.

    Returns a capability record. For generated_code=True, incomplete isolation
    raises IsolationUnavailable before user code. Trusted workers may continue
    with sandboxed=False and can call transform_features_isolated separately.
    """
    result: dict[str, Any] = {"sandboxed": False, "filesystem_isolated": False,
                              "network_isolated": False, "reason": ""}
    errors = []
    if not generated_code:
        def terminate_worker(signum, frame):
            raise SystemExit(128 + signum)
        signal.signal(signal.SIGTERM, terminate_worker)
    try:
        if generated_code and len(os.listdir("/proc/self/task")) != 1:
            raise IsolationUnavailable("Whole-worker Landlock isolation must be installed before creating helper threads")
        result["landlock_abi"] = _install_landlock(Path(work_dir).resolve(), Path(package_root).resolve())
        result["filesystem_isolated"] = True
    except Exception as exc:
        errors.append(str(exc))
    try:
        _deny_network_and_process_inspection(allow_process_cleanup=not generated_code)
        result["network_isolated"] = True
    except Exception as exc:
        errors.append(str(exc))
    result["sandboxed"] = result["filesystem_isolated"] and result["network_isolated"]
    result["reason"] = "; ".join(errors)
    print("FRANKEN_ISOLATION=" + json.dumps(result), file=sys.stderr, flush=True)
    if generated_code and not result["sandboxed"]:
        raise IsolationUnavailable(result["reason"] or "Complete isolation unavailable")
    return result


def _clean_env(work_dir: Path, package_root: Path, threads: int) -> dict[str, str]:
    env = {name: os.environ[name] for name in ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "LD_LIBRARY_PATH") if name in os.environ}
    env.update({"PYTHONPATH": str(package_root), "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONUNBUFFERED": "1", "TMPDIR": str(work_dir),
                "FRANKEN_WORK_DIR": str(work_dir), "FRANKEN_PACKAGE_ROOT": str(package_root)})
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        env[name] = str(max(1, int(threads)))
    return env


def _proc_self_pid() -> int:
    try:
        return int(os.readlink("/proc/self"))
    except (OSError, ValueError):
        return os.getpid()


def _direct_proc_children() -> set[int]:
    try:
        result = {int(value) for value in Path(f"/proc/self/task/{_proc_self_pid()}/children").read_text().split()}
    except (OSError, ValueError):
        result = set()
    if not result and _proc_self_pid() != os.getpid():
        parent = _proc_self_pid()
        try:
            for entry in os.scandir("/proc"):
                if not entry.name.isdigit():
                    continue
                try:
                    raw = Path(entry.path, "stat").read_text()
                    if int(raw[raw.rfind(")") + 2:].split()[1]) == parent:
                        result.add(int(entry.name))
                except (OSError, ValueError, IndexError):
                    pass
        except OSError:
            pass
    return result


def _process_tree(pid: int) -> tuple[int, set[int]]:
    if _psutil is not None and _proc_self_pid() == os.getpid():
        try:
            root = _psutil.Process(pid)
            processes = [root] + root.children(recursive=True)
            total, ids = 0, set()
            for process in processes:
                try:
                    total += process.memory_info().rss
                    ids.add(process.pid)
                except (_psutil.NoSuchProcess, _psutil.AccessDenied):
                    pass
            return total, ids
        except (_psutil.NoSuchProcess, _psutil.AccessDenied):
            return 0, set()
    records = {}
    try:
        pagesize = os.sysconf("SC_PAGE_SIZE")
        for entry in os.scandir("/proc"):
            if not entry.name.isdigit():
                continue
            try:
                raw = Path(entry.path, "stat").read_text()
                fields = raw[raw.rfind(")") + 2:].split()
                records[int(entry.name)] = (int(fields[1]), int(fields[2]), int(fields[21]) * pagesize)
            except (OSError, ValueError, IndexError):
                continue
    except OSError:
        return 0, set()
    ids = {p for p, (_, group, _) in records.items() if p == pid or group == pid}
    while True:
        grown = ids | {p for p, (parent, _, _) in records.items() if parent in ids}
        if grown == ids:
            break
        ids = grown
    return sum(records[p][2] for p in ids), ids


def _stop_processes(proc: subprocess.Popen, ids: set[int], grace_seconds: float = 0.25) -> None:
    # Some managed runtimes virtualize getpid/Popen IDs while /proc exposes a
    # different PID namespace. killpg uses the public Popen ID; do not pass
    # unrelated /proc identifiers back to that runtime's signal interface.
    if _proc_self_pid() != os.getpid():
        ids = {proc.pid}
    for sig in (signal.SIGTERM, signal.SIGKILL):
        group_signalled = False
        try:
            os.killpg(proc.pid, sig)
            group_signalled = True
        except (ProcessLookupError, PermissionError):
            pass
        # A single TERM lets trusted parents unwind and clean their own child
        # sessions. Sending TERM both to the group and its leader can interrupt
        # that cleanup handler twice. KILL additionally covers all descendants
        # visible in a normal Linux PID namespace, including separate sessions.
        signal_ids = ids if sig == signal.SIGKILL else ({proc.pid} if not group_signalled else set())
        for pid in signal_ids - {os.getpid(), proc.pid if group_signalled else -1}:
            try:
                os.kill(pid, sig)
            except (ProcessLookupError, PermissionError):
                pass
        if sig == signal.SIGTERM:
            try:
                proc.wait(timeout=max(0.0, grace_seconds))
            except subprocess.TimeoutExpired:
                pass
    try:
        proc.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        pass


def _process_result(status="error", **values) -> dict:
    return {"status": status, "returncode": None, "elapsed_seconds": 0.0,
            "peak_rss_mb": 0.0, "stdout_tail": "", "stderr_tail": "",
            "sandboxed": False, **values}


class ProcessHandle:
    """One owned process, supervised independently of its caller's polling.

    poll/cancel never wait for process termination. collect returns None until
    supervision and bounded pipe draining finish, then transfers the result
    exactly once. Handles are local Python objects, not serializable job IDs.
    """

    def __init__(self, deadline: float):
        self.deadline = deadline
        self.started = time.monotonic()
        self.pid = None
        self._lock = threading.Lock()
        self._finished = threading.Event()
        self._cancel = threading.Event()
        self._collected = False
        self._result = None
        self._snapshot = _process_result("running")
        self._thread = None

    def poll(self) -> dict:
        with self._lock:
            value = dict(self._snapshot)
            if not self._finished.is_set():
                value["elapsed_seconds"] = time.monotonic() - self.started
            return {**value, "done": self._finished.is_set(), "pid": self.pid,
                    "deadline_monotonic": self.deadline, "collected": self._collected}

    def collect(self) -> dict | None:
        with self._lock:
            if not self._finished.is_set():
                return None
            if self._collected:
                raise RuntimeError("Process result was already collected")
            self._collected = True
            return dict(self._result)

    def cancel(self) -> bool:
        with self._lock:
            if self._finished.is_set() or self._cancel.is_set():
                return False
            self._cancel.set()
            return True

    def wait(self, timeout: float | None = None) -> bool:
        """Wait for terminal supervision; does not collect the result."""
        return self._finished.wait(timeout)

    def _finish(self, result: dict) -> None:
        with self._lock:
            self._snapshot = dict(result)
            self._result = dict(result)
            self._finished.set()

    def _supervise(self, proc, monitor_pid, memory_mb, output_path, max_output_bytes):
        selector = None
        tails = {"stdout": b"", "stderr": b""}
        output_bytes = {"stdout": 0, "stderr": 0}
        peak, last_ids, status = 0, {proc.pid}, None
        exited_at, stopped = None, False
        try:
            selector = selectors.DefaultSelector()
            for label, stream in (("stdout", proc.stdout), ("stderr", proc.stderr)):
                os.set_blocking(stream.fileno(), False)
                selector.register(stream, selectors.EVENT_READ, label)
            while selector.get_map() or proc.poll() is None:
                now = time.monotonic()
                rss, ids = _process_tree(monitor_pid)
                peak = max(peak, rss)
                last_ids = ids or last_ids
                if status is None and now >= self.deadline:
                    status = "timeout"
                if status is None and self._cancel.is_set():
                    status = "cancelled"
                if status is None and memory_mb > 0 and rss > memory_mb * 1024 * 1024:
                    status = "memory_limit"
                if status is None and output_path is not None:
                    try:
                        if output_path.stat().st_size > max_output_bytes:
                            status = "output_limit"
                    except OSError:
                        pass
                if status is not None and not stopped:
                    _stop_processes(proc, last_ids)
                    stopped = True
                if proc.poll() is not None:
                    exited_at = exited_at or now
                    if now - exited_at > 0.3 and selector.get_map() and not stopped:
                        _stop_processes(proc, last_ids)
                        stopped = True
                    if now - exited_at > 1.0:
                        break
                delay = 0.1 if status is not None else min(0.1, max(0.0, self.deadline - now))
                for key, _ in selector.select(timeout=delay):
                    try:
                        chunk = os.read(key.fileobj.fileno(), 65536)
                    except BlockingIOError:
                        continue
                    except OSError:
                        chunk = b""
                    if chunk:
                        output_bytes[key.data] += len(chunk)
                        tails[key.data] = (tails[key.data] + chunk)[-16384:]
                    else:
                        selector.unregister(key.fileobj)
                        key.fileobj.close()
                with self._lock:
                    self._snapshot = _process_result(
                        status or "running", returncode=proc.returncode,
                        elapsed_seconds=time.monotonic() - self.started,
                        peak_rss_mb=peak / (1024 * 1024),
                        stdout_tail=tails["stdout"].decode("utf-8", "replace"),
                        stderr_tail=tails["stderr"].decode("utf-8", "replace"),
                        stdout_bytes=output_bytes["stdout"], stderr_bytes=output_bytes["stderr"])
        except BaseException as exc:
            status = status or "error"
            tails["stderr"] = (tails["stderr"] + str(exc).encode("utf-8", "replace"))[-16384:]
        finally:
            # Reap the leader and stop remaining owned children, even if the
            # leader exited normally and a child closed its inherited pipes.
            if not stopped:
                _stop_processes(proc, last_ids)
            if selector is not None:
                selector.close()
            for stream in (proc.stdout, proc.stderr):
                if stream and not stream.closed:
                    stream.close()
        # A short-lived child can write its output and close both pipes between
        # two samples. Recheck the file cap even when no more pipe events exist.
        if status is None and output_path is not None:
            try:
                if output_path.stat().st_size > max_output_bytes:
                    status = "output_limit"
            except OSError:
                pass
        stderr = tails["stderr"].decode("utf-8", "replace")
        isolated = False
        for line in stderr.splitlines():
            if line.startswith("FRANKEN_ISOLATION="):
                try:
                    isolated = bool(json.loads(line.split("=", 1)[1]).get("sandboxed"))
                except (ValueError, TypeError, AttributeError):
                    pass
        self._finish(_process_result(
            status or ("ok" if proc.returncode == 0 else "error"),
            returncode=proc.returncode, elapsed_seconds=time.monotonic() - self.started,
            peak_rss_mb=peak / (1024 * 1024), stdout_tail=tails["stdout"].decode("utf-8", "replace"),
            stderr_tail=stderr, sandboxed=isolated))


def start_process(command: list[str], work_dir: Path, package_root: Path, *,
                  deadline: float, threads: int, memory_mb: int,
                  pass_fds: tuple[int, ...] = (), extra_env: dict | None = None,
                  output_path: Path | None = None, max_output_bytes: int = 268435456) -> ProcessHandle:
    """Launch with an absolute monotonic deadline and sampled aggregate RSS.

    Output pipes retain at most 16 KiB each. A background supervisor enforces
    limits even while the owner is busy; poll itself never reads process files.
    """
    if isinstance(deadline, bool) or not isinstance(deadline, (int, float)) or not math.isfinite(deadline):
        raise ValueError("deadline must be a finite absolute monotonic time")
    handle = ProcessHandle(float(deadline))
    if time.monotonic() >= deadline:
        handle._finish(_process_result("timeout"))
        return handle
    env = _clean_env(work_dir, package_root, threads)
    env.update(extra_env or {})
    before = _direct_proc_children()
    try:
        proc = subprocess.Popen(command, cwd=work_dir, env=env,
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, start_new_session=True,
                                close_fds=True, pass_fds=pass_fds, bufsize=0)
    except Exception as exc:
        handle._finish(_process_result(stderr_tail=str(exc), elapsed_seconds=time.monotonic() - handle.started))
        return handle
    handle.pid = proc.pid
    monitor_pid = proc.pid
    if _proc_self_pid() != os.getpid():
        children = _direct_proc_children() - before
        if len(children) == 1:
            monitor_pid = children.pop()
    try:
        if hasattr(os, "sched_getaffinity"):
            cpus = sorted(os.sched_getaffinity(0))[:max(1, int(threads))]
            os.sched_setaffinity(proc.pid, set(cpus))
    except (OSError, ValueError):
        pass
    handle._thread = threading.Thread(
        target=handle._supervise, args=(proc, monitor_pid, memory_mb, output_path, max_output_bytes),
        name="frankenml-process-supervisor", daemon=True)
    try:
        handle._thread.start()
    except BaseException:
        _stop_processes(proc, {proc.pid})
        for stream in (proc.stdout, proc.stderr):
            if stream:
                stream.close()
        raise
    return handle


def _wait_process(handle: ProcessHandle, on_poll: Callable[[dict], None] | None = None) -> dict:
    """Compatibility wait; callbacks run on the owner, never the supervisor."""
    try:
        while not handle.wait(0.1):
            if on_poll is not None:
                on_poll(handle.poll())
        return handle.collect()
    except BaseException:
        handle.cancel()
        handle.wait(2.0)
        raise


def _run_process(command: list[str], work_dir: Path, package_root: Path,
                 timeout_seconds: float, threads: int, memory_mb: int,
                 pass_fds: tuple[int, ...] = (), extra_env: dict | None = None,
                 output_path: Path | None = None, max_output_bytes: int = 268435456,
                 on_poll: Callable[[dict], None] | None = None) -> dict:
    handle = start_process(command, work_dir, package_root,
                           deadline=time.monotonic() + timeout_seconds,
                           threads=threads, memory_mb=memory_mb, pass_fds=pass_fds,
                           extra_env=extra_env, output_path=output_path, max_output_bytes=max_output_bytes)
    return _wait_process(handle, on_poll)


def run_worker(request_path: Path, work_dir: Path, package_root: Path,
               timeout_seconds: float, threads: int = 8, memory_mb: int = 6500,
               generated_code: bool = False,
               on_poll: Callable[[dict], None] | None = None) -> dict:
    """Run frankenml_worker with clean environment and process-tree supervision."""
    return _wait_process(start_worker(request_path, work_dir, package_root, timeout_seconds,
                                     threads, memory_mb, generated_code), on_poll)


def start_worker(request_path: Path, work_dir: Path, package_root: Path,
                 timeout_seconds: float, threads: int = 8, memory_mb: int = 6500,
                 generated_code: bool = False, *, deadline: float | None = None) -> ProcessHandle:
    """Nonblocking run_worker; optional absolute deadline may only shorten time."""
    started = time.monotonic()
    limit = started + timeout_seconds
    if deadline is not None:
        if isinstance(deadline, bool) or not isinstance(deadline, (int, float)) or not math.isfinite(deadline):
            raise ValueError("deadline must be a finite absolute monotonic time")
        limit = min(limit, deadline)
    work_dir, package_root = Path(work_dir).resolve(), Path(package_root).resolve()
    request_path = Path(request_path).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    if generated_code:
        abi, error = _landlock_abi()
        if abi < 3:
            handle = ProcessHandle(limit)
            handle._finish(_process_result("sandbox_unavailable", elapsed_seconds=time.monotonic() - started,
                stderr_tail=f"Generated whole-worker code requires Landlock ABI >=3: {error}"))
            return handle
    return start_process([sys.executable, "-B", "-m", "frankenml_worker", str(request_path)],
                         work_dir, package_root, deadline=limit, threads=threads, memory_mb=memory_mb,
                         extra_env={"FRANKEN_REQUIRE_SANDBOX": "1" if generated_code else "0"})


def transform_features_isolated(code: str, frames: list,
                                timeout_seconds: float = 45.0, memory_mb: int = 2048,
                                threads: int = 1, work_dir: Path | None = None) -> dict:
    """Transform feature-only DataFrames in a fresh, fileless seccomp process.

    Result: status, frames (on success), elapsed_seconds, peak_rss_mb, isolation,
    sandboxed, error. Frames are serialized into a private temporary directory;
    no target, validation label, API key, or parent-process memory is inherited.
    The function fails closed if seccomp is unavailable.
    """
    from frankenml_llm import validate_feature_code
    import pickle
    started = time.monotonic()
    ok, reason = validate_feature_code(code)
    if not ok:
        return {"status": "invalid_feature_code", "frames": None, "elapsed_seconds": 0.0,
                "peak_rss_mb": 0.0, "sandboxed": False, "isolation": {}, "error": reason}
    if not isinstance(frames, list) or not frames:
        return {"status": "invalid_input", "frames": None, "elapsed_seconds": 0.0,
                "peak_rss_mb": 0.0, "sandboxed": False, "isolation": {}, "error": "Expected nonempty list of DataFrames"}
    package_root = Path(__file__).resolve().parent
    temp_parent = Path(work_dir).resolve() if work_dir else Path.cwd()
    temp_parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix="feature-sandbox-", dir=temp_parent) as folder:
            directory = Path(folder)
            input_path, output_path = directory / "features.pkl", directory / "result.json"
            with input_path.open("wb") as out:
                pickle.dump({"code": code, "frames": frames}, out, protocol=5)
            output_fd = os.open(output_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            try:
                result = _run_process([sys.executable, "-B", "-m", "frankenml_sandbox",
                    "--feature-child", str(input_path), str(output_fd)], directory, package_root,
                    timeout_seconds - (time.monotonic() - started), max(1, threads), memory_mb,
                    pass_fds=(output_fd,), output_path=output_path)
            finally:
                os.close(output_fd)
            result.update({"frames": None, "isolation": {}, "error": ""})
            if result["status"] != "ok":
                result["error"] = result["stderr_tail"][-4000:] or result["status"]
                result["elapsed_seconds"] = time.monotonic() - started
                return result
            if output_path.stat().st_size > 268435456:
                raise ValueError("Feature output exceeded 256 MiB")
            output = json.loads(output_path.read_text(encoding="utf-8"))
            result["isolation"] = output.get("isolation", {})
            result["sandboxed"] = bool(result["isolation"].get("filesystem_denied") and result["isolation"].get("network_denied"))
            if output.get("status") != "ok" or not result["sandboxed"]:
                result["status"] = output.get("status", "sandbox_unavailable")
                result["error"] = str(output.get("error", "Missing OS isolation attestation"))
            else:
                import pandas as pd
                encoded = output.get("frames", [])
                if len(encoded) != len(frames):
                    raise ValueError("Incorrect number of transformed frames")
                decoded = [pd.read_json(io.StringIO(value), orient="split", convert_dates=False,
                                        convert_axes=False, dtype=False) for value in encoded]
                for original, changed in zip(frames, decoded):
                    if len(original) != len(changed) or not original.index.equals(changed.index):
                        raise ValueError("Generated transform changed row index or count")
                    if changed.columns.has_duplicates or changed.shape[1] > max(64, original.shape[1] * 4 + 64):
                        raise ValueError("Invalid generated columns")
                result["frames"] = decoded
            result["elapsed_seconds"] = time.monotonic() - started
            return result
    except Exception as exc:
        return {"status": "error", "frames": None, "elapsed_seconds": time.monotonic() - started,
                "peak_rss_mb": 0.0, "sandboxed": False, "isolation": {}, "error": str(exc)}


def _feature_child(input_path: str, output_fd: int) -> int:
    # All imports and deserialization occur before restrictions, in a fresh
    # interpreter receiving only trusted serialized input features and code.
    import pickle
    import resource
    import traceback
    import numpy as np
    # NumPy 1.x exposes rec/char as attributes without importable numpy.rec /
    # numpy.char modules; NumPy 2.x loads them lazily. Attribute access warms
    # both layouts before the syscall filter denies further file imports.
    _numpy_runtime_modules = (np.rec, np.char, np.linalg)
    import pandas as pd
    from frankenml_llm import validate_feature_code
    with open(input_path, "rb") as inp:
        payload = pickle.load(inp)
    frames, code = payload["frames"], payload["code"]
    valid, reason = validate_feature_code(code)
    if not valid:
        raise ValueError(reason)
    if any(not isinstance(frame, pd.DataFrame) for frame in frames):
        raise ValueError("Inputs must be feature DataFrames")
    compiled = compile(code, "<generated-features>", "exec")
    # Warm up common serialization/datetime code before denying new file opens.
    pd.DataFrame({"x": [1.0, None], "s": ["a", "b"]}).to_json(orient="split", double_precision=15)
    pd.to_datetime(pd.Series(["2024-01-01", "2024-01-02"])).dt.year
    np.log1p(np.array([0.0, 1.0]))
    pd.Series(["a", None]).fillna("").str.len()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (268435456, 268435456))
    sys.stdout = sys.stderr  # generated print() cannot corrupt the result FD
    # Close every incidental descriptor. Only 0/1/2 plus the parent-created
    # output capability survive; no directory or original data FD is retained.
    os.closerange(3, output_fd)
    os.closerange(output_fd + 1, min(resource.getrlimit(resource.RLIMIT_NOFILE)[0], 1048576))
    isolation = {"mode": "seccomp_allowlist", "filesystem_denied": False,
                 "network_denied": False, "fresh_interpreter": True,
                 "input_contains_labels": False}
    try:
        _set_filter(_feature_syscalls(), allowlist=True)
        # Exercise the restrictions before executing any generated statement.
        try:
            probe_fd = os.open(input_path, os.O_RDONLY)
        except PermissionError:
            isolation["filesystem_denied"] = True
        else:
            os.close(probe_fd)
            raise IsolationUnavailable("Filesystem probe was unexpectedly permitted")
        try:
            probe_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        except PermissionError:
            isolation["network_denied"] = True
        else:
            probe_socket.close()
            raise IsolationUnavailable("Network probe was unexpectedly permitted")
        namespace = {"__builtins__": __builtins__, "pd": pd, "np": np, "math": math}
        exec(compiled, namespace)
        transformed = []
        probe_checks = 0

        def equivalent(a, b):
            if isinstance(a, list) and isinstance(b, list):
                return len(a) == len(b) and all(equivalent(x, y) for x, y in zip(a, b))
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)
            return a == b

        for frame in frames:
            changed = namespace["transform"](frame.copy(deep=True))
            if not isinstance(changed, pd.DataFrame):
                raise TypeError("transform(X) must return a DataFrame")
            if len(changed) != len(frame) or not changed.index.equals(frame.index):
                raise ValueError("transform changed row count, index or row order")
            if changed.columns.has_duplicates or changed.shape[1] > max(64, frame.shape[1] * 4 + 64):
                raise ValueError("Invalid generated column count/names")
            if any(not isinstance(c, str) or len(c) > 256 for c in changed.columns):
                raise ValueError("Generated column names must be short strings")
            # A cheap semantic check catches accidental batch aggregation and
            # order dependence that an AST allowlist cannot establish. This is
            # empirical validation of the row-wise contract, not a security
            # proof; the seccomp filter remains the OS boundary.
            if len(frame) > 1:
                positions_to_check = [[len(frame) - 1]]
                if len(frame) > 2:
                    positions_to_check.append([len(frame) // 2, 0])
                for positions in positions_to_check:
                    probe_input = frame.iloc[positions].copy(deep=True)
                    probe = namespace["transform"](probe_input)
                    if not isinstance(probe, pd.DataFrame) or not probe.index.equals(probe_input.index):
                        raise ValueError("Row-wise probe changed its row index")
                    expected = json.loads(changed.iloc[positions].to_json(orient="split", date_format="iso", double_precision=15))
                    actual = json.loads(probe.to_json(orient="split", date_format="iso", double_precision=15))
                    if (actual["columns"] != expected["columns"] or actual["index"] != expected["index"]
                            or not equivalent(actual["data"], expected["data"])):
                        raise ValueError("Row-wise consistency check failed on a reordered subset")
                    probe_checks += 1
            # JSON is inert for the receiver even if transform somehow returns
            # exotic Python objects. No untrusted pickle crosses back to parent.
            transformed.append(changed.to_json(orient="split", date_format="iso", double_precision=15))
        isolation["rowwise_probe_checks"] = probe_checks
        response = {"status": "ok", "isolation": isolation, "frames": transformed}
    except Exception as exc:
        response = {"status": "sandbox_unavailable" if isinstance(exc, IsolationUnavailable) else "error",
                    "isolation": isolation, "error": f"{type(exc).__name__}: {exc}"}
    encoded = json.dumps(response, ensure_ascii=False).encode("utf-8")
    view = memoryview(encoded)
    while view:
        written = os.write(output_fd, view[:1048576])
        view = view[written:]
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--feature-child":
        try:
            raise SystemExit(_feature_child(sys.argv[2], int(sys.argv[3])))
        except Exception as exc:
            print(f"Feature bootstrap failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            raise SystemExit(70)
    raise SystemExit("This module is an internal worker, not the submission entry point.")
